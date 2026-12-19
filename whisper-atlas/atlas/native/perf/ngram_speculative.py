"""N-gram / prompt-lookup speculative decoding (ATLAS3-133-R2).

Zero draft VRAM: instead of running a separate draft model, the drafter is an
n-gram index over the token sequence seen so far (prompt + already generated
tokens). To propose the next ``k`` tokens it matches the longest suffix n-gram
present earlier in the sequence and copies the tokens that followed the most
recent occurrence. The target model then verifies the whole draft in ONE
forward pass (causal LM logits), accepts the longest greedy-matching prefix and
emits the first mismatching token as a bonus — so output is token-for-token
identical to plain greedy decoding while needing far fewer target calls on
repetitive / prompt-copying text.

Public pieces:
    PromptLookupDrafter   incremental n-gram index + ``draft(k)``
    prompt_lookup_draft   stateless helper over a token list
    verify_greedy         accept draft prefix against target logits
    generate_greedy       plain target-only greedy baseline
    speculative_decode    prompt-lookup speculative decode with stats

No external deps beyond numpy; target model is any callable
``target_logits(seq) -> ndarray[len(seq), vocab]`` where row ``t`` predicts the
token after ``seq[t]`` (standard causal-LM output).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Hashable, Sequence

import numpy as np


class NgramSpecError(ValueError):
    """Raised for invalid drafter configuration or generation arguments."""


# ---- drafter -----------------------------------------------------------------

class PromptLookupDrafter:
    """N-gram index drafter over a token sequence (zero draft VRAM)."""

    def __init__(self, max_ngram: int = 3, min_ngram: int = 1, max_draft: int = 8) -> None:
        if isinstance(max_ngram, bool) or not isinstance(max_ngram, int) or max_ngram < 1:
            raise NgramSpecError("max_ngram must be a positive integer")
        if isinstance(min_ngram, bool) or not isinstance(min_ngram, int) or min_ngram < 1:
            raise NgramSpecError("min_ngram must be a positive integer")
        if min_ngram > max_ngram:
            raise NgramSpecError("min_ngram must be <= max_ngram")
        if isinstance(max_draft, bool) or not isinstance(max_draft, int) or max_draft < 1:
            raise NgramSpecError("max_draft must be a positive integer")
        self.max_ngram = max_ngram
        self.min_ngram = min_ngram
        self.max_draft = max_draft
        self.tokens: list[Hashable] = []
        # index[n][ngram_tuple] = list of start positions i (ngram = tokens[i:i+n])
        self._index: dict[int, dict[tuple, list[int]]] = {
            n: {} for n in range(min_ngram, max_ngram + 1)
        }

    def __len__(self) -> int:
        return len(self.tokens)

    def add_tokens(self, new_tokens: Sequence[Hashable]) -> None:
        """Append tokens and index every n-gram that ends at a new token."""
        for tok in new_tokens:
            self.tokens.append(tok)
            end = len(self.tokens)            # exclusive end of the new n-gram
            for n in range(self.min_ngram, self.max_ngram + 1):
                if end < n:
                    continue
                start = end - n
                key = tuple(self.tokens[start:end])
                self._index[n].setdefault(key, []).append(start)

    def occurrences(self, ngram: Sequence[Hashable]) -> list[int]:
        """Start positions where ``ngram`` appeared so far (oldest first)."""
        n = len(ngram)
        if n not in self._index:
            return []
        return list(self._index[n].get(tuple(ngram), ()))

    def draft(self, k: int | None = None, max_ngram: int | None = None) -> list[Hashable]:
        """Propose up to ``k`` continuation tokens for the current sequence.

        Tries the longest suffix n-gram first (down to ``min_ngram``) and uses
        the most recent occurrence in the sequence that has at least one token
        after it. Returns [] when no suffix n-gram matches.
        """
        if k is None:
            k = self.max_draft
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise NgramSpecError("k must be a non-negative integer")
        if k == 0 or not self.tokens:
            return []
        top = self.max_ngram if max_ngram is None else min(max_ngram, self.max_ngram)
        top = min(top, len(self.tokens))
        for n in range(top, self.min_ngram - 1, -1):
            key = tuple(self.tokens[-n:])
            starts = self._index[n].get(key)
            if not starts:
                continue
            for start in reversed(starts):
                cont_start = start + n
                # The current suffix occurrence itself has no tokens after it.
                if cont_start >= len(self.tokens):
                    continue
                out = list(self.tokens[cont_start:cont_start + k])
                if out:
                    return out
        return []


def prompt_lookup_draft(tokens: Sequence[Hashable], k: int = 8,
                        max_ngram: int = 3, min_ngram: int = 1) -> list[Hashable]:
    """Stateless prompt-lookup draft over an explicit token sequence."""
    drafter = PromptLookupDrafter(max_ngram=max_ngram, min_ngram=min_ngram,
                                  max_draft=max(k, 1))
    drafter.add_tokens(list(tokens))
    return drafter.draft(k=k)


# ---- verification & generation ----------------------------------------------

def _argmax_rows(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2:
        raise NgramSpecError("target logits must be 2-D (seq_len, vocab)")
    if arr.shape[1] < 1:
        raise NgramSpecError("target logits must have a non-empty vocabulary")
    return np.argmax(arr, axis=1)


def verify_greedy(target_logits: np.ndarray, draft_tokens: Sequence[Any],
                  context_len: int) -> tuple[int, Any]:
    """Verify draft tokens against target rows for ``context + draft``.

    ``target_logits`` has shape (context_len + len(draft), vocab); row
    ``context_len - 1 + i`` predicts the token after draft[i]. Returns
    ``(n_accepted, next_token)`` where ``next_token`` is the target's greedy
    token at the first mismatch, or the bonus token after all draft tokens.
    """
    draft = list(draft_tokens)
    rows = _argmax_rows(target_logits)
    if context_len < 1:
        raise NgramSpecError("context_len must be >= 1 (need a token to predict from)")
    if rows.shape[0] < context_len + len(draft):
        raise NgramSpecError("target_logits has fewer rows than context + draft")
    for i, tok in enumerate(draft):
        tgt = rows[context_len - 1 + i]
        if int(tgt) != tok:
            return i, int(tgt)
    return len(draft), int(rows[context_len - 1 + len(draft)])


def generate_greedy(target_logits: Callable[[list[Any]], np.ndarray],
                    prompt_ids: Sequence[Any], max_new_tokens: int,
                    eos_id: Any = None) -> list[Any]:
    """Plain target-only greedy decode (baseline; one forward per token)."""
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise NgramSpecError("max_new_tokens must be a non-negative integer")
    seq = list(prompt_ids)
    if not seq:
        raise NgramSpecError("prompt_ids must contain at least one token")
    out: list[Any] = []
    for _ in range(max_new_tokens):
        logits = np.asarray(target_logits(list(seq)))
        if logits.ndim != 2:
            raise NgramSpecError("target logits must be 2-D (seq_len, vocab)")
        nxt = int(np.argmax(logits[-1]))
        out.append(nxt)
        seq.append(nxt)
        if eos_id is not None and nxt == eos_id:
            break
    return out


@dataclass
class SpecStats:
    rounds: int = 0
    drafted: int = 0
    accepted: int = 0
    rejected_rounds: int = 0
    bonus_tokens: int = 0
    target_calls: int = 0
    fallback_calls: int = 0

    def as_dict(self, n_generated: int) -> dict[str, Any]:
        naive_calls = n_generated
        acc_rate = (self.accepted / self.drafted) if self.drafted else 0.0
        return {
            "rounds": self.rounds,
            "drafted": self.drafted,
            "accepted": self.accepted,
            "rejected_rounds": self.rejected_rounds,
            "bonus_tokens": self.bonus_tokens,
            "target_calls": self.target_calls,
            "fallback_calls": self.fallback_calls,
            "naive_target_calls": naive_calls,
            "acceptance_rate": round(acc_rate, 4),
            "tokens_per_round": round(n_generated / self.rounds, 4) if self.rounds else 0.0,
            "speedup_vs_naive": round(naive_calls / self.target_calls, 4) if self.target_calls else 0.0,
        }


@dataclass
class SpecResult:
    tokens: list[Any]
    stats: dict[str, Any] = field(default_factory=dict)


def speculative_decode(target_logits: Callable[[list[Any]], np.ndarray],
                       prompt_ids: Sequence[Any], max_new_tokens: int,
                       *, drafter: PromptLookupDrafter | None = None,
                       k: int | None = None,
                       eos_id: Any = None) -> SpecResult:
    """Prompt-lookup speculative greedy decoding.

    Output tokens are identical to ``generate_greedy`` on the same target.
    Each round: draft up to ``k`` tokens from the n-gram index, verify them in
    one target call, accept the matching prefix plus one target token, and feed
    the newly emitted tokens back into the index.
    """
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise NgramSpecError("max_new_tokens must be a non-negative integer")
    prompt = list(prompt_ids)
    if not prompt:
        raise NgramSpecError("prompt_ids must contain at least one token")
    if drafter is None:
        drafter = PromptLookupDrafter()
    drafter.add_tokens(prompt)
    seq = list(prompt)
    generated: list[Any] = []
    stats = SpecStats()

    if max_new_tokens == 0:
        return SpecResult(tokens=[], stats=stats.as_dict(0))

    while len(generated) < max_new_tokens:
        remaining = max_new_tokens - len(generated)
        ctx_len = len(seq)
        want = min(k if k is not None else drafter.max_draft, remaining)
        draft = drafter.draft(k=want) if want > 0 else []
        stats.rounds += 1

        if not draft:
            # No n-gram hit (or no budget): plain target step.
            logits = np.asarray(target_logits(list(seq)))
            rows = _argmax_rows(logits)
            nxt = int(rows[-1])
            stats.target_calls += 1
            stats.fallback_calls += 1
            generated.append(nxt)
            seq.append(nxt)
            drafter.add_tokens([nxt])
            if eos_id is not None and nxt == eos_id:
                break
            continue

        draft = draft[:remaining]
        stats.drafted += len(draft)
        ext = seq + list(draft)
        logits = np.asarray(target_logits(ext))
        stats.target_calls += 1
        n_acc, next_tok = verify_greedy(logits, draft, ctx_len)
        stats.accepted += n_acc
        if n_acc < len(draft):
            stats.rejected_rounds += 1

        emitted = list(draft[:n_acc])
        if n_acc == len(draft):
            # All draft tokens accepted: emit the target's bonus token if room.
            if len(emitted) < remaining:
                emitted.append(next_tok)
                stats.bonus_tokens += 1
        else:
            # First mismatching token from the target is always emitted.
            emitted.append(next_tok)
        for tok in emitted:
            generated.append(tok)
            seq.append(tok)
            drafter.add_tokens([tok])
            if eos_id is not None and tok == eos_id:
                return SpecResult(tokens=generated,
                                  stats=stats.as_dict(len(generated)))
    return SpecResult(tokens=generated, stats=stats.as_dict(len(generated)))


if __name__ == "__main__":
    import pytest  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    code = pytest.main([str(Path(__file__).with_name("test_ngram_speculative.py")),
                        "-q", "-p", "no:cacheprovider", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3_133_OK")
    raise SystemExit(code)
