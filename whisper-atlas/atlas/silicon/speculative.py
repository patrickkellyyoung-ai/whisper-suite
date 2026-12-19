"""SILICON-098: Automatic Speculative Decoding Engine (draft + target).

Speculative decoding (Leviathan et al., 2023): a cheap draft model
proposes ``gamma`` tokens autoregressively; the target model scores
all of them in (conceptually) one parallel pass; each draft token is
accepted with probability ``min(1, p(x) / q(x))`` where ``p``/``q`` are
the target/draft probabilities; on the first rejection a corrected
token is sampled from ``norm(max(0, p - q))``; if every draft token is
accepted, one extra token is sampled from the target's next
distribution.  The output distribution is exactly the target's.

This implementation is the hardware-independent engine core: draft
and target are injected callables ``tokens -> next-token probs`` (in
production the NVRTC CUDA bridge supplies the target; a 0.5B draft is
just a small callable).  ``greedy=True`` switches to argmax decoding
where acceptance is token equality and the output is exactly the
target's greedy sequence, deterministically.

>>> engine = SpeculativeEngine(draft, target, speculation_len=4, seed=0)
... result = engine.generate(prompt=(1, 2), max_new_tokens=16)
... result.stats.acceptance_rate
0.83...
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

__all__ = [
    "SpeculativeEngine", "SpecResult", "SpecStats", "residual_distribution",
]

Probs = Sequence[float]
ModelFn = Callable[[tuple], Probs]


def _normalize(probs) -> list:
    vals = [max(0.0, float(p)) for p in probs]
    total = sum(vals)
    if total <= 0:
        raise ValueError("model returned an all-zero probability distribution")
    return [v / total for v in vals]


def residual_distribution(p, q) -> list:
    """norm(max(0, p - q)) - the corrected distribution after a rejection."""
    diffs = [max(0.0, float(a) - float(b)) for a, b in zip(p, q)]
    total = sum(diffs)
    if total <= 0:
        return _normalize(p)  # p == q everywhere the draft sampled; fall back to p
    return [d / total for d in diffs]


def _sample(probs: list, rng: random.Random) -> int:
    r = rng.random()
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if r < acc:
            return i
    return len(probs) - 1


def _argmax(probs) -> int:
    return max(range(len(probs)), key=lambda i: probs[i])


@dataclass
class SpecStats:
    rounds: int = 0
    proposed: int = 0
    accepted: int = 0
    rejected_rounds: int = 0
    draft_evals: int = 0
    target_evals: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0


@dataclass
class SpecResult:
    tokens: list                      # generated tokens only (no prompt)
    finish_reason: str                # "length" | "stop"
    stats: SpecStats = field(default_factory=SpecStats)


class SpeculativeEngine:
    def __init__(self, draft_fn: ModelFn, target_fn: ModelFn,
                 speculation_len: int = 4, seed: int = 0, greedy: bool = False):
        if speculation_len < 1:
            raise ValueError(f"speculation_len must be >= 1, got {speculation_len}")
        self.draft_fn = draft_fn
        self.target_fn = target_fn
        self.speculation_len = speculation_len
        self.greedy = greedy
        self._rng = random.Random(seed)
        self.stats = SpecStats()

    def _draft(self, tokens: tuple):
        self.stats.draft_evals += 1
        return _normalize(self.draft_fn(tokens))

    def _target(self, tokens: tuple):
        self.stats.target_evals += 1
        return _normalize(self.target_fn(tokens))

    def _pick(self, probs: list) -> int:
        return _argmax(probs) if self.greedy else _sample(probs, self._rng)

    def generate(self, prompt_tokens: Sequence[int], max_new_tokens: int,
                 eos_token_id: Optional[int] = None) -> SpecResult:
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
        tokens = [int(t) for t in prompt_tokens]
        out: list = []
        self.stats = SpecStats()
        if max_new_tokens == 0:
            return SpecResult([], "length", self.stats)

        while len(out) < max_new_tokens:
            self.stats.rounds += 1
            gamma = min(self.speculation_len, max_new_tokens - len(out))
            # 1) draft proposes gamma tokens (autoregressive)
            draft_tokens: list = []
            draft_probs: list = []
            ctx = tuple(tokens)
            for _ in range(gamma):
                q = self._draft(ctx)
                x = self._pick(q)
                draft_tokens.append(x)
                draft_probs.append(q)
                ctx = ctx + (x,)
            # 2) target scores gamma+1 positions in one pass
            target_probs = []
            tctx = tuple(tokens)
            for x in draft_tokens:
                target_probs.append(self._target(tctx))
                tctx = tctx + (x,)
            target_probs.append(self._target(tctx))

            # 3) verify with rejection sampling
            round_done_stop = False
            for i, x in enumerate(draft_tokens):
                self.stats.proposed += 1
                p = target_probs[i]
                q = draft_probs[i]
                if self.greedy:
                    accepted = _argmax(p) == x
                else:
                    accept_prob = min(1.0, p[x] / q[x]) if q[x] > 0 else 0.0
                    accepted = self._rng.random() < accept_prob
                if not accepted:
                    self.stats.rejected_rounds += 1
                    bonus = _argmax(residual_distribution(p, q)) if self.greedy \
                        else _sample(residual_distribution(p, q), self._rng)
                    out.append(bonus)
                    tokens.append(bonus)
                    round_done_stop = eos_token_id is not None and bonus == eos_token_id
                    break
                self.stats.accepted += 1
                out.append(x)
                tokens.append(x)
                if eos_token_id is not None and x == eos_token_id:
                    round_done_stop = True
                    break
                if len(out) >= max_new_tokens:
                    break
            else:
                # all draft tokens accepted and room remains: bonus token
                # from the target's (gamma+1)-th distribution
                if len(out) < max_new_tokens:
                    bonus = self._pick(target_probs[-1])
                    out.append(bonus)
                    tokens.append(bonus)
                    if eos_token_id is not None and bonus == eos_token_id:
                        round_done_stop = True
            if round_done_stop:
                return SpecResult(out, "stop", self.stats)
        return SpecResult(out, "length", self.stats)
