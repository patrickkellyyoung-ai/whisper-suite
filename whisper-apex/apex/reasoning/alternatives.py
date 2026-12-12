"""APEX-119: criteria-based alternative evaluator.

Given candidate alternatives (plans, tools, models, fixes...) and weighted
criteria, ``AlternativeEvaluator.evaluate`` returns a ranked, *explained*
decision. Fully deterministic - no model calls, no wall-clock, no global RNG.

Pipeline
1. **Validate** criteria and alternatives (unknown criterion keys, NaN/inf,
   bool-as-number and out-of-scale ordinals are errors, not guesses).
2. **Hard constraints** (``min_value`` / ``max_value`` / ``must_be`` / ``min_level``):
   violators are eliminated and listed with every reason; if none survive,
   ``NoViableAlternativeError`` carries those reasons.
3. **Normalise** each criterion to [0, 1] with direction applied (``minimize``
   inverts): numeric -> min-max over the survivors (or fixed ``bounds``), boolean
   -> 1/0, ordinal -> level index / (n-1). A criterion on which every survivor is
   equal contributes the neutral 0.5 to all of them. A missing value follows the
   criterion's ``missing`` policy: ``reject`` (error), ``zero`` or ``neutral``.
4. **Score** = sum(weight_i * normalised_i) with weights scaled to sum to 1.
   Ranking ties break on id so the order never depends on input order.
5. **Analyse**: Pareto dominance, margin to the runner-up, an *exact* weight
   sensitivity (score differences are linear in one criterion's weight, so the
   weight at which the winner flips is solved, not sampled), a seeded
   Monte-Carlo robustness estimate, and a per-alternative explanation.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from apex.contracts import ApexError

NUMERIC, BOOLEAN, ORDINAL = "numeric", "boolean", "ordinal"
MAXIMIZE, MINIMIZE = "maximize", "minimize"
MISSING_POLICIES = ("reject", "zero", "neutral")


class NoViableAlternativeError(ApexError):
    def __init__(self, eliminated: list):
        detail = "; ".join(f"{e.id}: {', '.join(e.reasons)}" for e in eliminated) or "no alternatives given"
        super().__init__("NO_VIABLE_ALTERNATIVE", f"every alternative violates a hard constraint ({detail})", recoverable=True)
        self.eliminated = eliminated


def _bad(code: str, msg: str) -> ApexError:
    return ApexError(code, msg)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


@dataclass(frozen=True)
class Criterion:
    name: str
    weight: float = 1.0
    kind: str = NUMERIC
    direction: str = MAXIMIZE
    levels: tuple = ()  # ordinal scale, lowest -> highest
    bounds: Optional[tuple] = None  # fixed (lo, hi) numeric normalisation range
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    must_be: Optional[bool] = None
    min_level: Optional[Any] = None
    missing: str = "reject"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise _bad("INVALID_CRITERIA", "criterion name must be a non-empty string")
        if not _is_num(self.weight) or self.weight <= 0:
            raise _bad("INVALID_CRITERIA", f"{self.name}: weight must be a positive finite number, got {self.weight!r}")
        if self.kind not in (NUMERIC, BOOLEAN, ORDINAL):
            raise _bad("INVALID_CRITERIA", f"{self.name}: kind must be numeric/boolean/ordinal, got {self.kind!r}")
        if self.direction not in (MAXIMIZE, MINIMIZE):
            raise _bad("INVALID_CRITERIA", f"{self.name}: direction must be maximize/minimize, got {self.direction!r}")
        if self.missing not in MISSING_POLICIES:
            raise _bad("INVALID_CRITERIA", f"{self.name}: missing must be one of {MISSING_POLICIES}")
        if self.kind == ORDINAL:
            if len(self.levels) < 2 or len(set(self.levels)) != len(self.levels):
                raise _bad("INVALID_CRITERIA", f"{self.name}: ordinal criteria need >= 2 distinct levels")
            if self.min_level is not None and self.min_level not in self.levels:
                raise _bad("INVALID_CRITERIA", f"{self.name}: min_level {self.min_level!r} is not one of the levels")
        elif self.levels or self.min_level is not None:
            raise _bad("INVALID_CRITERIA", f"{self.name}: levels/min_level only apply to ordinal criteria")
        if self.kind == NUMERIC:
            for lab, v in (("min_value", self.min_value), ("max_value", self.max_value)):
                if v is not None and not _is_num(v):
                    raise _bad("INVALID_CRITERIA", f"{self.name}: {lab} must be a finite number")
            if self.min_value is not None and self.max_value is not None and self.min_value > self.max_value:
                raise _bad("INVALID_CRITERIA", f"{self.name}: min_value > max_value")
            if self.bounds is not None and not (len(self.bounds) == 2 and all(_is_num(b) for b in self.bounds) and self.bounds[0] < self.bounds[1]):
                raise _bad("INVALID_CRITERIA", f"{self.name}: bounds must be (lo, hi) with lo < hi")
        elif self.min_value is not None or self.max_value is not None or self.bounds is not None:
            raise _bad("INVALID_CRITERIA", f"{self.name}: min_value/max_value/bounds only apply to numeric criteria")
        if self.kind != BOOLEAN and self.must_be is not None:
            raise _bad("INVALID_CRITERIA", f"{self.name}: must_be only applies to boolean criteria")


@dataclass(frozen=True)
class Alternative:
    id: str
    scores: Mapping[str, Any]
    label: str = ""


@dataclass(frozen=True)
class Eliminated:
    id: str
    reasons: tuple


@dataclass
class ScoredAlternative:
    id: str
    label: str
    score: float
    rank: int
    normalized: dict
    contributions: dict
    flags: list = field(default_factory=list)  # e.g. "missing: cost (treated as zero)"
    dominated_by: list = field(default_factory=list)

    @property
    def strengths(self) -> list:
        return [c for c, _ in sorted(self.contributions.items(), key=lambda kv: (-kv[1], kv[0]))[:2] if self.contributions[c] > 0]


@dataclass(frozen=True)
class Sensitivity:
    criterion: str
    direction: str  # "increase" | "decrease": which way the weight must move to flip the winner
    factor: float  # multiply the criterion's weight by this to reach the tipping point
    flips_to: str


@dataclass
class Evaluation:
    ranked: list
    eliminated: list
    weights: dict
    pareto_front: list
    sensitivity: dict  # criterion -> Sensitivity | None (None: no weight change can flip the winner)
    robustness: float
    margin: float

    @property
    def winner(self) -> ScoredAlternative:
        return self.ranked[0]

    def get(self, alt_id: str) -> ScoredAlternative:
        for s in self.ranked:
            if s.id == alt_id:
                return s
        raise KeyError(alt_id)

    def explain(self) -> str:
        w = self.winner
        out = [f"winner: {w.id} (score {w.score:.4f}, margin {self.margin:.4f}, robustness {self.robustness:.0%})"]
        for s in self.ranked:
            parts = ", ".join(f"{c}={v:.3f}" for c, v in s.contributions.items())
            out.append(f"  #{s.rank} {s.id}: {s.score:.4f} [{parts}]" + (f" flags={s.flags}" if s.flags else "")
                       + (f" dominated by {s.dominated_by}" if s.dominated_by else ""))
        for e in self.eliminated:
            out.append(f"  eliminated {e.id}: {'; '.join(e.reasons)}")
        for c, s in self.sensitivity.items():
            out.append(f"  sensitivity {c}: " + ("winner is stable for any weight" if s is None else
                       f"{s.direction} weight x{s.factor:.3f} flips the winner to {s.flips_to}"))
        out.append(f"  pareto front: {self.pareto_front}")
        return "\n".join(out)


class AlternativeEvaluator:
    def __init__(self, criteria: Sequence[Criterion], *, seed: int = 0, samples: int = 500, perturbation: float = 0.2):
        crit = list(criteria)
        if not crit:
            raise _bad("INVALID_CRITERIA", "at least one criterion is required")
        names = [c.name for c in crit]
        if len(set(names)) != len(names):
            raise _bad("INVALID_CRITERIA", f"duplicate criterion names: {sorted({n for n in names if names.count(n) > 1})}")
        if not (isinstance(samples, int) and samples >= 0) or not (0 <= perturbation < 1):
            raise _bad("INVALID_CRITERIA", "samples must be >= 0 and perturbation in [0, 1)")
        self.criteria, self.seed, self.samples, self.perturbation = crit, seed, samples, perturbation
        total = sum(c.weight for c in crit)
        self.weights = {c.name: c.weight / total for c in crit}

    # ------------------------------------------------------------------ validation
    def _validate(self, alternatives: Sequence[Alternative]) -> None:
        known = {c.name: c for c in self.criteria}
        seen = set()
        for a in alternatives:
            if not isinstance(a, Alternative) or not isinstance(a.id, str) or not a.id:
                raise _bad("INVALID_ALTERNATIVE", f"alternatives need a non-empty string id, got {a!r}")
            if a.id in seen:
                raise _bad("INVALID_ALTERNATIVE", f"duplicate alternative id {a.id!r}")
            seen.add(a.id)
            extra = sorted(set(a.scores) - set(known))
            if extra:
                raise _bad("INVALID_ALTERNATIVE", f"{a.id}: unknown criteria {extra} (known: {sorted(known)})")
            for name, v in a.scores.items():
                c = known[name]
                if v is None:
                    continue
                if c.kind == NUMERIC and not _is_num(v):
                    raise _bad("INVALID_ALTERNATIVE", f"{a.id}.{name}: expected a finite number, got {v!r}")
                if c.kind == BOOLEAN and not isinstance(v, bool):
                    raise _bad("INVALID_ALTERNATIVE", f"{a.id}.{name}: expected a bool, got {v!r}")
                if c.kind == ORDINAL and v not in c.levels:
                    raise _bad("INVALID_ALTERNATIVE", f"{a.id}.{name}: {v!r} is not one of {list(c.levels)}")

    def _violations(self, a: Alternative) -> list:
        why = []
        for c in self.criteria:
            v = a.scores.get(c.name)
            if v is None:
                if c.missing == "reject":
                    why.append(f"{c.name}: missing value (policy reject)")
                continue
            if c.kind == NUMERIC:
                if c.min_value is not None and v < c.min_value:
                    why.append(f"{c.name}={v} < min {c.min_value}")
                if c.max_value is not None and v > c.max_value:
                    why.append(f"{c.name}={v} > max {c.max_value}")
            elif c.kind == BOOLEAN and c.must_be is not None and v != c.must_be:
                why.append(f"{c.name} must be {c.must_be}")
            elif c.kind == ORDINAL and c.min_level is not None and c.levels.index(v) < c.levels.index(c.min_level):
                why.append(f"{c.name}={v} below minimum level {c.min_level}")
        return why

    # ------------------------------------------------------------------ normalisation
    def _normalise(self, survivors: list) -> tuple:
        norm: dict = {a.id: {} for a in survivors}
        flags: dict = {a.id: [] for a in survivors}
        for c in self.criteria:
            vals = [a.scores.get(c.name) for a in survivors]
            present = [v for v in vals if v is not None]
            if c.kind == NUMERIC:
                lo, hi = c.bounds if c.bounds else ((min(present), max(present)) if present else (0.0, 0.0))
                def f(v, lo=lo, hi=hi):
                    return 0.5 if hi == lo else min(1.0, max(0.0, (v - lo) / (hi - lo)))
            elif c.kind == BOOLEAN:
                def f(v):
                    return 1.0 if v else 0.0
            else:
                n = len(c.levels)
                def f(v, c=c, n=n):
                    return c.levels.index(v) / (n - 1)
            for a in survivors:
                v = a.scores.get(c.name)
                if v is None:
                    x = 0.0 if c.missing == "zero" else 0.5
                    flags[a.id].append(f"missing: {c.name} (treated as {'zero' if c.missing == 'zero' else 'neutral'})")
                else:
                    x = f(v)
                    if c.direction == MINIMIZE:
                        x = 1.0 - x
                norm[a.id][c.name] = x
        return norm, flags

    # ------------------------------------------------------------------ analysis
    @staticmethod
    def _dominates(x: Mapping, y: Mapping) -> bool:
        return all(x[k] >= y[k] for k in x) and any(x[k] > y[k] for k in x)

    def _scores(self, norm: Mapping, weights: Mapping) -> dict:
        return {aid: sum(weights[c] * v for c, v in n.items()) for aid, n in norm.items()}

    @staticmethod
    def _order(scores: Mapping) -> list:
        return sorted(scores, key=lambda i: (-round(scores[i], 12), i))

    def _sensitivity(self, norm: Mapping, winner: str) -> dict:
        out: dict = {}
        for c in self.criteria:
            wc, best = self.weights[c.name], None
            for b in norm:
                if b == winner:
                    continue
                delta = norm[winner][c.name] - norm[b][c.name]  # winner's edge on this criterion
                if delta == 0:
                    continue
                rest = sum(self.weights[k] * (norm[winner][k] - norm[b][k]) for k in self.weights if k != c.name)
                f_star = -rest / (wc * delta)  # weight factor where winner and b tie
                # f_star == 1 is an exact tie settled only by id: any move toward the rival flips it
                if delta > 0 and 0 < f_star <= 1:
                    cand = Sensitivity(c.name, "decrease", f_star, b)
                elif delta < 0 and f_star >= 1:
                    cand = Sensitivity(c.name, "increase", f_star, b)
                else:
                    continue
                if best is None or abs(math.log(max(cand.factor, 1e-12))) < abs(math.log(max(best.factor, 1e-12))):
                    best = cand
            out[c.name] = best
        return out

    def _robustness(self, norm: Mapping, winner: str) -> float:
        if self.samples == 0 or len(norm) < 2:
            return 1.0
        rng = random.Random(self.seed)
        stable = 0
        for _ in range(self.samples):
            w = {c: self.weights[c] * (1 + rng.uniform(-self.perturbation, self.perturbation)) for c in self.weights}
            tot = sum(w.values())
            s = self._scores(norm, {c: v / tot for c, v in w.items()})
            stable += self._order(s)[0] == winner
        return stable / self.samples

    # ------------------------------------------------------------------ public API
    def evaluate(self, alternatives: Sequence[Alternative]) -> Evaluation:
        alts = list(alternatives)
        self._validate(alts)
        eliminated, survivors = [], []
        for a in alts:
            why = self._violations(a)
            (eliminated if why else survivors).append(Eliminated(a.id, tuple(why)) if why else a)
        if not survivors:
            raise NoViableAlternativeError(eliminated)
        norm, flags = self._normalise(survivors)
        scores = self._scores(norm, self.weights)
        order = self._order(scores)
        label = {a.id: a.label for a in survivors}
        ranked = [ScoredAlternative(i, label[i], scores[i], r + 1, dict(norm[i]),
                                    {c: self.weights[c] * v for c, v in norm[i].items()}, flags[i])
                  for r, i in enumerate(order)]
        for s in ranked:
            s.dominated_by = sorted(o for o in norm if o != s.id and self._dominates(norm[o], norm[s.id]))
        front = sorted(s.id for s in ranked if not s.dominated_by)
        winner = order[0]
        margin = scores[winner] - scores[order[1]] if len(order) > 1 else scores[winner]
        return Evaluation(ranked, eliminated, dict(self.weights), front, self._sensitivity(norm, winner),
                          self._robustness(norm, winner), margin)

    def compare(self, evaluation: Evaluation, a: str, b: str) -> str:
        """Why ``a`` ranks above/below ``b``: per-criterion contribution differences."""
        sa, sb = evaluation.get(a), evaluation.get(b)
        diffs = sorted(((c, sa.contributions[c] - sb.contributions[c]) for c in sa.contributions), key=lambda kv: (-abs(kv[1]), kv[0]))
        verdict = "ahead of" if sa.score > sb.score else "behind" if sa.score < sb.score else "tied with"
        return f"{a} is {verdict} {b} by {abs(sa.score - sb.score):.4f}: " + ", ".join(f"{c} {d:+.4f}" for c, d in diffs if d != 0)


__all__ = ["Alternative", "AlternativeEvaluator", "BOOLEAN", "Criterion", "Eliminated", "Evaluation", "MAXIMIZE",
           "MINIMIZE", "NUMERIC", "NoViableAlternativeError", "ORDINAL", "ScoredAlternative", "Sensitivity"]
