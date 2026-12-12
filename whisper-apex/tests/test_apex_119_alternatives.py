"""APEX-119: criteria-based alternative evaluator.

Pass token: ``APEX-119 PASS`` (printed when run directly).
"""
import itertools
import math
import random
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ApexError  # noqa: E402
from apex.reasoning.alternatives import (  # noqa: E402
    BOOLEAN, MAXIMIZE, MINIMIZE, NUMERIC, ORDINAL, Alternative, AlternativeEvaluator, Criterion,
    NoViableAlternativeError,
)


def alt(i, **scores):
    return Alternative(i, scores, label=f"option {i}")


def ev(criteria, alts, **kw):
    return AlternativeEvaluator(criteria, **kw).evaluate(alts)


# ------------------------------------------------------------------ worked example (hand computed)
def test_hand_computed_ranking_with_direction_ordinal_and_boolean_criteria():
    crit = [Criterion("quality", 3), Criterion("cost", 2, direction=MINIMIZE),
            Criterion("risk", 1, kind=ORDINAL, direction=MINIMIZE, levels=("low", "medium", "high")),
            Criterion("reversible", 2, kind=BOOLEAN)]
    alts = [alt("A", quality=90, cost=100, risk="high", reversible=False),
            alt("B", quality=70, cost=40, risk="low", reversible=True),
            alt("C", quality=80, cost=70, risk="medium", reversible=True)]
    r = ev(crit, alts)
    # weights /8: quality .375 cost .25 risk .125 reversible .25
    # quality minmax over [70,90]: A 1, B 0, C .5 ; cost (min) over [40,100]: A 0, B 1, C .5
    # risk (min) levels idx/2 inverted: high 0, low 1, medium .5 ; reversible: A 0, B 1, C 1
    assert r.get("A").score == pytest.approx(0.375 * 1 + 0.25 * 0 + 0.125 * 0 + 0.25 * 0)
    assert r.get("B").score == pytest.approx(0.375 * 0 + 0.25 * 1 + 0.125 * 1 + 0.25 * 1)
    assert r.get("C").score == pytest.approx(0.375 * .5 + 0.25 * .5 + 0.125 * .5 + 0.25 * 1)
    assert [s.id for s in r.ranked] == ["B", "C", "A"] and [s.rank for s in r.ranked] == [1, 2, 3]
    assert r.get("B").score == pytest.approx(0.625) and r.get("C").score == pytest.approx(0.625)
    assert r.winner.id == "B", "an exact score tie is broken by id, not by input order"
    assert r.margin == pytest.approx(0.0)
    assert r.weights == {"quality": .375, "cost": .25, "risk": .125, "reversible": .25}


def test_scores_are_bounded_contributions_sum_to_score_and_weights_normalise():
    rng = random.Random(1)
    for _ in range(100):
        crit = [Criterion(f"c{i}", rng.uniform(.1, 9), direction=rng.choice([MAXIMIZE, MINIMIZE])) for i in range(rng.randint(1, 5))]
        alts = [Alternative(f"a{j}", {c.name: rng.uniform(-50, 50) for c in crit}) for j in range(rng.randint(1, 6))]
        r = ev(crit, alts)
        assert sum(r.weights.values()) == pytest.approx(1.0)
        for s in r.ranked:
            assert 0.0 - 1e-12 <= s.score <= 1.0 + 1e-12
            assert sum(s.contributions.values()) == pytest.approx(s.score)
            assert all(0.0 <= v <= 1.0 for v in s.normalized.values())
        assert [s.score for s in r.ranked] == sorted((s.score for s in r.ranked), reverse=True)


def test_scaling_every_weight_by_a_constant_changes_nothing():
    base = [Criterion("a", 1), Criterion("b", 2.5, direction=MINIMIZE)]
    alts = [alt("x", a=1, b=9), alt("y", a=5, b=3), alt("z", a=3, b=1)]
    r1 = ev(base, alts)
    r2 = ev([replace(c, weight=c.weight * 7.3) for c in base], alts)
    assert [(s.id, round(s.score, 12)) for s in r1.ranked] == [(s.id, round(s.score, 12)) for s in r2.ranked]


# ------------------------------------------------------------------ normalisation details
def test_minimize_inverts_and_constant_criteria_are_neutral():
    r = ev([Criterion("cost", direction=MINIMIZE), Criterion("same")], [alt("a", cost=10, same=4), alt("b", cost=20, same=4)])
    assert r.get("a").normalized == {"cost": 1.0, "same": 0.5} and r.get("b").normalized == {"cost": 0.0, "same": 0.5}


def test_fixed_bounds_clamp_and_do_not_depend_on_the_candidate_set():
    c = [Criterion("latency_ms", direction=MINIMIZE, bounds=(0, 1000))]
    r1 = ev(c, [alt("a", latency_ms=100), alt("b", latency_ms=300)])
    r2 = ev(c, [alt("a", latency_ms=100), alt("b", latency_ms=300), alt("c", latency_ms=5000)])
    assert r1.get("a").normalized["latency_ms"] == pytest.approx(0.9) == r2.get("a").normalized["latency_ms"]
    assert r2.get("c").normalized["latency_ms"] == 0.0, "values beyond the bounds clamp to the worst score"


# ------------------------------------------------------------------ hard constraints
def test_hard_constraints_eliminate_with_every_reason_and_do_not_distort_normalisation():
    crit = [Criterion("quality", min_value=60), Criterion("cost", direction=MINIMIZE, max_value=100),
            Criterion("safe", kind=BOOLEAN, must_be=True),
            Criterion("tier", kind=ORDINAL, levels=("bronze", "silver", "gold"), min_level="silver")]
    alts = [alt("ok1", quality=70, cost=50, safe=True, tier="silver"), alt("ok2", quality=90, cost=80, safe=True, tier="gold"),
            alt("weak", quality=10, cost=10, safe=True, tier="gold"),
            alt("dear", quality=99, cost=500, safe=True, tier="gold"),
            alt("unsafe", quality=80, cost=60, safe=False, tier="bronze")]
    r = ev(crit, alts)
    reasons = {e.id: e.reasons for e in r.eliminated}
    assert reasons["weak"] == ("quality=10 < min 60",)
    assert reasons["dear"] == ("cost=500 > max 100",)
    assert set(reasons["unsafe"]) == {"safe must be True", "tier=bronze below minimum level silver"}
    assert [s.id for s in r.ranked] == ["ok2", "ok1"]
    # min-max ran over the two survivors only: the eliminated outliers (10, 99) did not squash the scale
    assert r.get("ok1").normalized["quality"] == 0.0 and r.get("ok2").normalized["quality"] == 1.0


def test_nothing_survives_raises_with_all_reasons():
    with pytest.raises(NoViableAlternativeError) as ei:
        ev([Criterion("q", min_value=50)], [alt("a", q=1), alt("b", q=2)])
    e = ei.value
    assert e.code == "NO_VIABLE_ALTERNATIVE" and e.recoverable
    assert [(x.id, x.reasons) for x in e.eliminated] == [("a", ("q=1 < min 50",)), ("b", ("q=2 < min 50",))]
    assert "a: q=1 < min 50" in str(e)
    with pytest.raises(NoViableAlternativeError, match="no alternatives"):
        ev([Criterion("q")], [])


def test_boundary_values_satisfy_inclusive_constraints():
    r = ev([Criterion("q", min_value=5, max_value=9)], [alt("lo", q=5), alt("hi", q=9), alt("below", q=4.999), alt("above", q=9.001)])
    assert {s.id for s in r.ranked} == {"lo", "hi"} and {e.id for e in r.eliminated} == {"below", "above"}


# ------------------------------------------------------------------ missing values
def test_missing_value_policies():
    mk = lambda pol: [Criterion("q"), Criterion("t", missing=pol)]  # noqa: E731
    alts = [alt("full", q=5, t=10), alt("part", q=5)]
    rej = ev(mk("reject"), alts)
    assert [e.id for e in rej.eliminated] == ["part"] and "missing value" in rej.eliminated[0].reasons[0]
    z = ev(mk("zero"), alts)
    assert z.get("part").normalized["t"] == 0.0 and z.get("part").flags == ["missing: t (treated as zero)"]
    n = ev(mk("neutral"), alts)
    assert n.get("part").normalized["t"] == 0.5 and "neutral" in n.get("part").flags[0]
    assert n.get("full").flags == []
    # None behaves like absent
    assert ev(mk("zero"), [alt("p", q=5, t=None), alt("f", q=5, t=3)]).get("p").normalized["t"] == 0.0


# ------------------------------------------------------------------ determinism / ties
def test_ranking_is_independent_of_input_order_and_ties_break_by_id():
    crit = [Criterion("a"), Criterion("b", 2)]
    alts = [alt("d", a=1, b=1), alt("b", a=1, b=1), alt("c", a=3, b=0), alt("a", a=1, b=1)]
    orders = {tuple(s.id for s in ev(crit, list(p)).ranked) for p in itertools.permutations(alts)}
    assert len(orders) == 1
    ranked = list(orders)[0]
    assert ranked.index("a") < ranked.index("b") < ranked.index("d"), "identical alternatives tie-break by id"


def test_single_alternative_and_input_is_not_mutated():
    a = alt("only", q=3)
    r = ev([Criterion("q")], [a])
    assert r.winner.id == "only" and r.margin == r.winner.score and r.robustness == 1.0 and r.pareto_front == ["only"]
    assert dict(a.scores) == {"q": 3}


# ------------------------------------------------------------------ pareto
def test_pareto_dominance_and_front():
    crit = [Criterion("speed"), Criterion("cost", direction=MINIMIZE)]
    alts = [alt("fast_cheap", speed=9, cost=1), alt("slow_dear", speed=1, cost=9), alt("fast_dear", speed=9, cost=9),
            alt("slow_cheap", speed=1, cost=1), alt("clone", speed=9, cost=1)]
    r = ev(crit, alts)
    assert r.get("slow_dear").dominated_by == ["fast_cheap", "slow_cheap", "clone", "fast_dear"] or set(r.get("slow_dear").dominated_by) >= {"fast_cheap"}
    assert set(r.get("fast_dear").dominated_by) == {"fast_cheap", "clone"}
    assert set(r.get("slow_cheap").dominated_by) == {"fast_cheap", "clone"}
    assert r.get("fast_cheap").dominated_by == [] and r.get("clone").dominated_by == [], "equal alternatives do not dominate each other"
    assert r.pareto_front == ["clone", "fast_cheap"]
    # a dominated alternative can never beat its dominator
    for s in r.ranked:
        for d in s.dominated_by:
            assert r.get(d).score >= s.score


# ------------------------------------------------------------------ sensitivity (verified by brute force)
def _winner_with_scaled_weight(criteria, alts, name, factor):
    scaled = [replace(c, weight=c.weight * factor) if c.name == name else c for c in criteria]
    return AlternativeEvaluator(scaled, samples=0).evaluate(alts).winner.id


def test_sensitivity_flip_points_are_exact_against_brute_force_reevaluation():
    rng = random.Random(20261212)
    checked_flips = checked_stable = 0
    for trial in range(120):
        crit = [Criterion(f"c{i}", rng.uniform(.5, 5), direction=rng.choice([MAXIMIZE, MINIMIZE])) for i in range(rng.randint(2, 4))]
        alts = [Alternative(f"a{j}", {c.name: rng.uniform(0, 100) for c in crit}) for j in range(rng.randint(2, 5))]
        r = ev(crit, alts)
        for c in crit:
            s = r.sensitivity[c.name]
            if s is None:
                for f in (1e-9, 0.01, 0.5, 2, 10, 1000, 1e6):
                    assert _winner_with_scaled_weight(crit, alts, c.name, f) == r.winner.id, (trial, c.name, f)
                checked_stable += 1
                continue
            assert (s.direction == "decrease") == (s.factor <= 1) and s.factor > 0
            eps = 1e-6
            near, far = (s.factor * (1 + eps), s.factor * (1 - eps)) if s.direction == "decrease" else (s.factor * (1 - eps), s.factor * (1 + eps))
            assert _winner_with_scaled_weight(crit, alts, c.name, near) == r.winner.id, f"still stable just before the tipping point (trial {trial})"
            assert _winner_with_scaled_weight(crit, alts, c.name, far) == s.flips_to, f"flips to {s.flips_to} just past it (trial {trial})"
            checked_flips += 1
    assert checked_flips > 60 and checked_stable > 20, (checked_flips, checked_stable)


def test_sensitivity_reports_the_nearest_tipping_point():
    crit = [Criterion("a", 2), Criterion("b", 1)]
    alts = [alt("w", a=10, b=6), alt("x", a=0, b=10), alt("y", a=2, b=9)]
    r = ev(crit, alts)
    # normalised a: w 1, x 0, y .2 ; b: w 0, x 1, y .75 ; weights 2/3, 1/3 -> w .667, x .333, y .383
    assert r.winner.id == "w" and r.get("x").score == pytest.approx(1 / 3) and r.get("y").score == pytest.approx(0.38333, abs=1e-4)
    sa, sb = r.sensitivity["a"], r.sensitivity["b"]
    # a's weight must halve to tip to x (x ties at factor .5; y would need .469 which is farther from 1 only in log terms)
    assert (sa.direction, sa.flips_to) == ("decrease", "x") and sa.factor == pytest.approx(0.5)
    assert (sb.direction, sb.flips_to) == ("increase", "x") and sb.factor == pytest.approx(2.0)


def test_exact_tie_is_settled_by_id_and_any_move_toward_the_rival_flips_it():
    crit = [Criterion("a"), Criterion("b")]
    r = ev(crit, [alt("w", a=10, b=6), alt("x", a=0, b=10)])
    assert r.get("w").score == pytest.approx(r.get("x").score) and r.winner.id == "w"
    assert r.margin == pytest.approx(0.0)
    sa, sb = r.sensitivity["a"], r.sensitivity["b"]
    assert (sa.direction, sa.factor, sa.flips_to) == ("decrease", pytest.approx(1.0), "x")
    assert (sb.direction, sb.factor, sb.flips_to) == ("increase", pytest.approx(1.0), "x")
    assert _winner_with_scaled_weight(crit, [alt("w", a=10, b=6), alt("x", a=0, b=10)], "a", 0.999) == "x"
    assert _winner_with_scaled_weight(crit, [alt("w", a=10, b=6), alt("x", a=0, b=10)], "a", 1.001) == "w"


def test_dominant_winner_is_stable_under_every_weight_and_fully_robust():
    crit = [Criterion("a"), Criterion("b", 4)]
    r = ev(crit, [alt("best", a=10, b=10), alt("mid", a=5, b=5), alt("low", a=0, b=0)])
    assert r.sensitivity == {"a": None, "b": None} and r.robustness == 1.0


# ------------------------------------------------------------------ robustness
def test_robustness_is_deterministic_seeded_and_reflects_how_close_the_race_is():
    crit = [Criterion("a"), Criterion("b")]
    close = [alt("p", a=10, b=4.9), alt("q", a=4.9, b=10.01)]
    clear = [alt("p", a=10, b=9), alt("q", a=1, b=2)]
    r1, r2 = ev(crit, close, seed=3), ev(crit, close, seed=3)
    assert r1.robustness == r2.robustness and 0.2 < r1.robustness < 0.9
    assert ev(crit, clear).robustness == 1.0
    assert ev(crit, close, samples=0).robustness == 1.0
    wide = ev(crit, close, seed=3, perturbation=0.9).robustness
    assert wide != r1.robustness or wide < 1.0


# ------------------------------------------------------------------ explanations
def test_explain_and_compare_are_grounded_in_the_numbers():
    crit = [Criterion("quality", 3), Criterion("cost", 1, direction=MINIMIZE)]
    r = ev(crit, [alt("A", quality=9, cost=9), alt("B", quality=5, cost=1), alt("C", quality=1, cost=9, )], seed=1)
    text = r.explain()
    assert text.startswith("winner: A") and "#1 A:" in text and "#3 C:" in text and "pareto front" in text
    assert "dominated by ['A', 'B']" in text and "sensitivity quality" in text  # C is worse than both on every criterion
    cmp = AlternativeEvaluator(crit).compare(r, "A", "B")
    assert cmp.startswith("A is ahead of B by") and "quality +" in cmp and "cost -" in cmp
    assert r.get("A").strengths[0] == "quality"
    with pytest.raises(KeyError):
        r.get("nope")


# ------------------------------------------------------------------ validation
@pytest.mark.parametrize("kw", [
    {"name": ""}, {"name": "x", "weight": 0}, {"name": "x", "weight": -1}, {"name": "x", "weight": float("inf")},
    {"name": "x", "weight": True}, {"name": "x", "kind": "fuzzy"}, {"name": "x", "direction": "up"},
    {"name": "x", "missing": "guess"}, {"name": "x", "kind": ORDINAL}, {"name": "x", "kind": ORDINAL, "levels": ("a", "a")},
    {"name": "x", "kind": ORDINAL, "levels": ("a", "b"), "min_level": "z"}, {"name": "x", "levels": ("a", "b")},
    {"name": "x", "min_value": 5, "max_value": 1}, {"name": "x", "min_value": float("nan")},
    {"name": "x", "bounds": (5, 5)}, {"name": "x", "kind": BOOLEAN, "min_value": 1}, {"name": "x", "must_be": True},
])
def test_invalid_criteria_are_rejected(kw):
    with pytest.raises(ApexError) as ei:
        Criterion(**kw)
    assert ei.value.code == "INVALID_CRITERIA"


def test_invalid_evaluator_and_alternative_inputs_are_rejected():
    with pytest.raises(ApexError, match="at least one"):
        AlternativeEvaluator([])
    with pytest.raises(ApexError, match="duplicate criterion"):
        AlternativeEvaluator([Criterion("a"), Criterion("a")])
    with pytest.raises(ApexError):
        AlternativeEvaluator([Criterion("a")], samples=-1)
    with pytest.raises(ApexError):
        AlternativeEvaluator([Criterion("a")], perturbation=1.0)
    crit = [Criterion("n"), Criterion("flag", kind=BOOLEAN), Criterion("lvl", kind=ORDINAL, levels=("lo", "hi"))]
    base = {"n": 1, "flag": True, "lvl": "lo"}
    bad = [
        ({**base, "n": float("nan")}, "finite number"), ({**base, "n": float("inf")}, "finite number"),
        ({**base, "n": True}, "finite number"), ({**base, "n": "5"}, "finite number"),
        ({**base, "flag": 1}, "expected a bool"), ({**base, "lvl": "medium"}, "not one of"),
        ({**base, "typo": 1}, "unknown criteria"),
    ]
    for scores, msg in bad:
        with pytest.raises(ApexError, match=msg) as ei:
            ev(crit, [Alternative("x", scores)])
        assert ei.value.code == "INVALID_ALTERNATIVE"
    with pytest.raises(ApexError, match="duplicate alternative"):
        ev(crit, [Alternative("x", base), Alternative("x", base)])
    with pytest.raises(ApexError, match="non-empty string id"):
        ev(crit, [Alternative("", base)])


# ------------------------------------------------------------------ realistic use
def test_choosing_a_repair_strategy_for_a_failing_test_run():
    crit = [Criterion("likelihood_fix", 5), Criterion("files_touched", 2, direction=MINIMIZE, bounds=(0, 20)),
            Criterion("risk", 3, kind=ORDINAL, direction=MINIMIZE, levels=("low", "medium", "high"), min_level=None),
            Criterion("keeps_tests", 4, kind=BOOLEAN, must_be=True), Criterion("minutes", 1, direction=MINIMIZE, max_value=60)]
    alts = [Alternative("patch_null_check", dict(likelihood_fix=.7, files_touched=1, risk="low", keeps_tests=True, minutes=5)),
            Alternative("rewrite_module", dict(likelihood_fix=.95, files_touched=12, risk="high", keeps_tests=True, minutes=50)),
            Alternative("delete_failing_test", dict(likelihood_fix=1.0, files_touched=1, risk="low", keeps_tests=False, minutes=1)),
            Alternative("upgrade_dependency", dict(likelihood_fix=.8, files_touched=2, risk="medium", keeps_tests=True, minutes=90))]
    r = ev(crit, alts)
    assert {e.id for e in r.eliminated} == {"delete_failing_test", "upgrade_dependency"}
    assert dict((e.id, e.reasons) for e in r.eliminated)["delete_failing_test"] == ("keeps_tests must be True",)
    assert r.winner.id == "patch_null_check" and [s.id for s in r.ranked] == ["patch_null_check", "rewrite_module"]
    assert math.isfinite(r.margin) and r.margin > 0


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-p", "no:cacheprovider"])
    if rc == 0:
        print("PASS: criteria evaluator ranks deterministically, eliminates on hard constraints, and its sensitivity analysis is exact")
        print("APEX-119 PASS: criteria-based alternative evaluator")
    raise SystemExit(rc)
