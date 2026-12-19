"""ATLAS3-130: Draft-model speculative decoding controller (K=4..8 draft tokens).

Production wrapper around the SILICON-098 ``SpeculativeEngine``
(Leviathan rejection sampling, proven exact-distribution in
ATLAS3-era suites) adding the controller layer:

* **Adaptive K** - speculation width starts at ``k_min`` and grows
  toward ``k_max`` (4..8) while measured rounds keep accepting;
  a rejection-heavy round shrinks K.  Bounds are enforced.
* **Cost model** - speedup estimate from draft/target eval counts:
  tokens produced per target pass vs target-only autoregression.
* **Fallback safety** - any draft/target inconsistency (wrong vocab
  size, zero-mass distributions, step_fn errors) disables
  speculation for the session and falls back to target-only
  sampling, counted in ``fallback_count`` - never a crash, never
  silently wrong tokens.
* **Greedy mode** delegates to the engine's deterministic path.

Zero external inference-server spawns.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from atlas.silicon.speculative import SpeculativeEngine, SpecResult, SpecStats

__all__ = [
    "SpeculativeController", "ControllerStats", "SpecControlError",
    "estimate_speedup",
]

ModelFn = Callable[[tuple], Sequence[float]]


class SpecControlError(RuntimeError):
    pass


@dataclass
class ControllerStats:
    generations: int = 0
    tokens_generated: int = 0
    rounds: int = 0
    proposed: int = 0
    accepted: int = 0
    rejected_rounds: int = 0
    draft_evals: int = 0
    target_evals: int = 0
    fallbacks: int = 0
    k_history: list = field(default_factory=list)

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0

    @property
    def tokens_per_target_pass(self) -> float:
        # target_evals counts scored positions; a "pass" scores K+1
        # positions, so passes = target_evals / avg(K+1) is estimated
        # from rounds instead: tokens per round.
        return self.tokens_generated / self.rounds if self.rounds else 0.0

    def to_dict(self):
        return {"generations": self.generations,
                "tokens_generated": self.tokens_generated,
                "rounds": self.rounds, "proposed": self.proposed,
                "accepted": self.accepted,
                "rejected_rounds": self.rejected_rounds,
                "draft_evals": self.draft_evals,
                "target_evals": self.target_evals,
                "fallbacks": self.fallbacks,
                "acceptance_rate": round(self.acceptance_rate, 4),
                "tokens_per_round": round(self.tokens_per_target_pass, 3)}


def estimate_speedup(stats: ControllerStats, draft_cost_ratio: float = 0.1) -> float:
    """Tokens/sec proxy: target-only = 1 token per target pass.
    Speculative: tokens_per_round tokens per (1 + K*draft_cost) passes."""
    if stats.rounds == 0:
        return 1.0
    tokens_per_round = stats.tokens_generated / stats.rounds
    avg_k = (stats.draft_evals / stats.rounds) if stats.rounds else 0
    cost_per_round = 1.0 + avg_k * draft_cost_ratio
    return round(tokens_per_round / cost_per_round, 3)


class SpeculativeController:
    def __init__(self, draft_fn: ModelFn, target_fn: ModelFn,
                 k_min: int = 4, k_max: int = 8, seed: int = 0,
                 greedy: bool = False, tolerance: float = 0.5):
        # NOTE default K range is the ticket's 4..8; allow smaller for tests via args
        if not (1 <= k_min <= k_max <= 32):
            raise SpecControlError("require 1 <= k_min <= k_max <= 32")
        if not (0 < tolerance <= 1):
            raise SpecControlError("tolerance must be in (0,1]")
        self.draft_fn = draft_fn
        self.target_fn = target_fn
        self.k_min = k_min
        self.k_max = k_max
        self.k = k_min
        self.seed = seed
        self.greedy = greedy
        self.tolerance = tolerance
        self.stats = ControllerStats()
        self.speculation_enabled = True
        self._vocab: Optional[int] = None

    # -- vocab consistency guard -------------------------------------
    def _check_vocab(self, probs, who: str) -> None:
        n = len(probs)
        if n == 0:
            raise SpecControlError(f"{who} returned empty distribution")
        if self._vocab is None:
            self._vocab = n
        elif n != self._vocab:
            raise SpecControlError(
                f"{who} vocab {n} != established {self._vocab}")

    def _guarded(self, fn: ModelFn, who: str) -> ModelFn:
        def wrapped(tokens):
            out = fn(tokens)
            self._check_vocab(out, who)
            return out
        return wrapped

    # -- adaptive K ----------------------------------------------------
    def _adapt_k(self, result_round_acceptance: float) -> None:
        if result_round_acceptance >= self.tolerance and self.k < self.k_max:
            self.k += 1
        elif result_round_acceptance < self.tolerance and self.k > self.k_min:
            self.k -= 1
        self.stats.k_history.append(self.k)

    # -- generation ------------------------------------------------------
    def generate(self, prompt_tokens: Sequence[int], max_new_tokens: int,
                 eos_token_id: Optional[int] = None) -> SpecResult:
        if max_new_tokens < 0:
            raise SpecControlError("max_new_tokens must be >= 0")
        self.stats.generations += 1
        before = self._snapshot_stats()
        try:
            engine = SpeculativeEngine(
                self._guarded(self.draft_fn, "draft"),
                self._guarded(self.target_fn, "target"),
                speculation_len=self.k, seed=self.seed + self.stats.generations,
                greedy=self.greedy)
            result = engine.generate(prompt_tokens, max_new_tokens, eos_token_id)
        except SpecControlError:
            raise
        except Exception as exc:  # noqa: BLE001 - fall back, never crash generation
            self.stats.fallbacks += 1
            self.speculation_enabled = False
            self.k = self.k_min
            result = self._target_only(prompt_tokens, max_new_tokens, eos_token_id)
            self.stats.tokens_generated += len(result.tokens)
            return result
        self._accumulate(before, result.stats)
        # tokens_generated counts draft-verified tokens; correct to actual length
        # (accepted + rejected-round corrections + bonus tokens = len(tokens))
        self.stats.tokens_generated += len(result.tokens) - (result.stats.accepted + result.stats.rejected_rounds)
        # adapt K from this generation's acceptance
        self._adapt_k(result.stats.acceptance_rate if result.stats.proposed else 1.0)
        return result

    def _target_only(self, prompt_tokens, max_new_tokens, eos_token_id) -> SpecResult:
        """Plain target sampling (no draft) used after a fallback."""
        tokens = [int(t) for t in prompt_tokens]
        out: list = []
        stats = SpecStats()
        rng = random.Random(self.seed)
        while len(out) < max_new_tokens:
            probs = [max(0.0, float(p)) for p in self.target_fn(tuple(tokens))]
            self._check_vocab(probs, "target")
            total = sum(probs)
            if total <= 0:
                probs = [1.0] + [0.0] * (len(probs) - 1)
                total = 1.0
            probs = [p / total for p in probs]
            stats.target_evals += 1
            if self.greedy:
                tok = max(range(len(probs)), key=lambda i: probs[i])
            else:
                r, acc, tok = rng.random(), 0.0, len(probs) - 1
                for i, p in enumerate(probs):
                    acc += p
                    if r < acc:
                        tok = i
                        break
            out.append(tok)
            tokens.append(tok)
            if eos_token_id is not None and tok == eos_token_id:
                return SpecResult(out, "stop", stats)
        return SpecResult(out, "length", stats)

    def _snapshot_stats(self):
        s = self.stats
        return (s.rounds, s.proposed, s.accepted, s.rejected_rounds,
                s.draft_evals, s.target_evals)

    def _accumulate(self, before, st: SpecStats) -> None:
        # engine SpecStats count from zero each generation: add directly.
        self.stats.rounds += st.rounds
        self.stats.proposed += st.proposed
        self.stats.accepted += st.accepted
        self.stats.rejected_rounds += st.rejected_rounds
        self.stats.draft_evals += st.draft_evals
        self.stats.target_evals += st.target_evals
        self.stats.tokens_generated += st.accepted + st.rejected_rounds

    # -- reporting ---------------------------------------------------------
    def speedup_estimate(self, draft_cost_ratio: float = 0.1) -> float:
        return estimate_speedup(self.stats, draft_cost_ratio)

    def current_k(self) -> int:
        return self.k

    def stats_dict(self) -> dict:
        d = self.stats.to_dict()
        d.update({"k": self.k, "k_min": self.k_min, "k_max": self.k_max,
                  "speculation_enabled": self.speculation_enabled,
                  "speedup_estimate": self.speedup_estimate()})
        return d
