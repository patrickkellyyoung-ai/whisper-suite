"""ATLAS-415: speculative draft-model decoding hook (lossless greedy).

Exact greedy speculative verification: a small draft model proposes
``gamma`` tokens autoregressively; the target model then verifies them in
**one** parallel forward over ``context + draft_tokens``. The longest
draft prefix matching the target's own greedy predictions is accepted,
the first mismatch is replaced by the target's prediction (correction),
and a fully-accepted round gains the target's bonus token — so the output
stream is bit-identical to target-only greedy decoding by construction,
for any draft quality. Draft calls are cheap sequential steps; target
calls drop from ``tokens`` to ``rounds``.

Model protocol (duck-typed):
  * draft:  ``next_logits(ids) -> seq of floats`` (last-position logits)
            or ``propose(ids, gamma) -> list[int]``
  * target: ``logits(ids) -> (seq, vocab)`` rows (nested lists or tensor)

``TorchModelAdapter`` adapts ``TorchCudaModel`` (ATLAS-130) to both sides.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def _argmax(row) -> int:
    # Works for lists and torch tensors alike.
    if hasattr(row, "argmax"):
        return int(row.argmax().item())
    return max(range(len(row)), key=lambda i: row[i])


def _rows(logits) -> list:
    if hasattr(logits, "tolist"):
        return logits.tolist()
    return list(logits)


@dataclass
class SpecStats:
    rounds: int = 0
    proposed: int = 0
    accepted: int = 0
    target_calls: int = 0
    draft_calls: int = 0
    draft_failures: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0

    def to_dict(self) -> dict:
        return {**{k: getattr(self, k) for k in
                   ("rounds", "proposed", "accepted", "target_calls", "draft_calls", "draft_failures")},
                "acceptance_rate": self.acceptance_rate}


class TorchModelAdapter:
    """Adapt a TorchCudaModel to both draft and target protocols."""

    def __init__(self, model):
        self.model = model

    def next_logits(self, ids: list[int]):
        return self.model.forward(list(ids))[-1]

    def logits(self, ids: list[int]):
        return self.model.forward(list(ids))

    def propose(self, ids: list[int], gamma: int) -> list[int]:
        out, cur = [], list(ids)
        for _ in range(gamma):
            tok = _argmax(self.next_logits(cur))
            out.append(tok)
            cur.append(tok)
        return out


class SpeculativeDecoder:
    """Lossless greedy speculative decoding over draft/target callables."""

    def __init__(self, draft, target, gamma: int = 4):
        if gamma < 1:
            raise ValueError(f"gamma must be >= 1, got {gamma}")
        self.draft, self.target, self.gamma = draft, target, int(gamma)

    def _propose(self, ids: list[int], gamma: int, stats: SpecStats) -> list[int]:
        propose = getattr(self.draft, "propose", None)
        if callable(propose):
            stats.draft_calls += 1
            return [int(t) for t in propose(list(ids), gamma)]
        out, cur = [], list(ids)
        for _ in range(gamma):
            stats.draft_calls += 1
            tok = _argmax(self.draft.next_logits(list(cur)))
            out.append(tok)
            cur.append(tok)
        return out

    def decode(self, prompt: list[int], max_new: int) -> tuple[list[int], SpecStats]:
        """Greedy-decode ``max_new`` tokens; output == target-only greedy."""
        if not prompt:
            raise ValueError("prompt must be non-empty")
        if max_new < 0:
            raise ValueError("max_new must be >= 0")
        ids = list(prompt)
        stats = SpecStats()
        while len(ids) - len(prompt) < max_new:
            stats.rounds += 1
            remaining = max_new - (len(ids) - len(prompt))
            want = min(self.gamma, remaining)
            try:
                draft_tokens = self._propose(ids, want, stats)[:want]
            except Exception:
                # Draft failure must not kill decoding: fall back to one
                # target-only token this round (still lossless greedy).
                stats.draft_failures += 1
                stats.target_calls += 1
                rows = _rows(self.target.logits(list(ids)))
                ids.append(_argmax(rows[-1]))
                continue
            stats.proposed += len(draft_tokens)
            # One parallel target pass over context + draft tokens.
            stats.target_calls += 1
            rows = _rows(self.target.logits(ids + draft_tokens))
            base = len(ids) - 1  # rows[base] predicts the first draft token
            accepted = 0
            for j, dtok in enumerate(draft_tokens):
                if _argmax(rows[base + j]) == dtok:
                    accepted += 1
                else:
                    break
            # Accepted prefix + exactly one extra token: the target's own
            # prediction after the accepted prefix (correction on mismatch,
            # bonus on full acceptance). This is what makes greedy lossless.
            round_tokens = list(draft_tokens[:accepted])
            if len(round_tokens) < remaining:
                round_tokens.append(_argmax(rows[base + accepted]))
            round_tokens = round_tokens[:remaining]
            if not round_tokens:  # defensive: never spin without progress
                break
            ids.extend(round_tokens)
            stats.accepted += min(accepted, len(round_tokens))
        return ids[len(prompt):], stats
