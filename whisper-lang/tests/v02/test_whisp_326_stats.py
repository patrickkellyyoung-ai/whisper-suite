"""WHISP-326: Whisper stdlib statistics.

Acceptance: ``pytest tests/v02/test_whisp_326_stats.py`` matches analytical reference values.

References used (independent of the module): closed-form results (1..n), published Anscombe-quartet values, exact
``fractions.Fraction`` arithmetic, Python's ``statistics`` and NumPy.

Run:  python tests/v02/test_whisp_326_stats.py     (or pytest)
"""
from __future__ import annotations

import math
import random
import statistics as pystats
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib import stats_lib as st  # noqa: E402
from whisper_lang.stdlib.stats_lib import RunningStats, StatsError  # noqa: E402
from whisper_lang.vm import values as V  # noqa: E402

ONE_TO_100 = list(range(1, 101))
ANSCOMBE = {
    "I": ([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5], [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
    "II": ([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5], [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
    "III": ([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5], [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
    "IV": ([8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8], [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]),
}


def code(e) -> str:
    return e.value.code


def exact_mean(xs):
    return float(sum(Fraction(x) for x in xs) / len(xs))


def exact_var(xs, ddof):
    m = sum(Fraction(x) for x in xs) / len(xs)
    return float(sum((Fraction(x) - m) ** 2 for x in xs) / (len(xs) - ddof))


# ================================================================================ closed-form references
def test_one_to_hundred_matches_closed_forms():
    n = 100
    assert st.mean(ONE_TO_100) == 50.5
    assert st.median(ONE_TO_100) == 50.5
    assert st.pvariance(ONE_TO_100) == pytest.approx((n * n - 1) / 12, rel=1e-15)        # 833.25
    assert st.variance(ONE_TO_100) == pytest.approx(n * (n + 1) / 12, rel=1e-15)         # 841.666...
    assert st.pstdev(ONE_TO_100) == pytest.approx(math.sqrt(833.25), rel=1e-15)
    assert st.stdev(ONE_TO_100) == pytest.approx(math.sqrt(841 + 2 / 3), rel=1e-15)
    assert (st.minimum(ONE_TO_100), st.maximum(ONE_TO_100)) == (1, 100)
    assert st.p50(ONE_TO_100) == 50.5 and st.p95(ONE_TO_100) == pytest.approx(95.05, abs=1e-12)
    assert st.p99(ONE_TO_100) == pytest.approx(99.01, abs=1e-12)


@pytest.mark.parametrize("n", [2, 3, 7, 10, 101, 1000])
def test_arithmetic_sequence_formulas(n):
    xs = list(range(1, n + 1))
    assert st.mean(xs) == (n + 1) / 2
    assert st.pvariance(xs) == pytest.approx((n * n - 1) / 12, rel=1e-13)
    assert st.variance(xs) == pytest.approx(n * (n + 1) / 12, rel=1e-13)


def test_constant_data_has_zero_variance_and_exact_mean():
    xs = [0.1] * 1000
    assert st.mean(xs) == 0.1 and st.pvariance(xs) == 0.0 and st.stdev(xs) == 0.0 and st.median(xs) == 0.1


@pytest.mark.parametrize("name", ["I", "II", "III", "IV"])
def test_anscombes_quartet_published_values(name):
    x, y = ANSCOMBE[name]
    r = st.linear_regression(x, y)
    assert r.slope == pytest.approx(0.5001, abs=6e-4)
    reference = pystats.linear_regression(x, y)
    assert r.intercept == pytest.approx(reference.intercept, abs=1e-12)
    assert st.pearson(x, y) == pytest.approx(0.8165, abs=2e-3)
    assert r.r2 == pytest.approx(0.667, abs=2e-3) and r.n == 11
    assert st.mean(x) == pytest.approx(9.0, abs=1e-12) and st.mean(y) == pytest.approx(7.50, abs=0.01)
    assert st.variance(x) == pytest.approx(11.0 if name != "IV" else 11.0, abs=1e-9)
    assert r.predict(10) == pytest.approx(8.0, abs=0.01)           # y = 3 + 0.5x


def test_exact_linear_relationships():
    xs = [0, 1, 2, 3, 4, 5]
    r = st.linear_regression(xs, [3 * x + 2 for x in xs])
    assert (r.slope, r.intercept, r.r2) == (pytest.approx(3.0, abs=1e-12), pytest.approx(2.0, abs=1e-12), 1.0)
    assert st.pearson(xs, [3 * x + 2 for x in xs]) == pytest.approx(1.0, abs=1e-15)
    assert st.pearson(xs, [-x for x in xs]) == pytest.approx(-1.0, abs=1e-15)
    r = st.linear_regression([1, 2, 3, 4], [10, 10, 10, 10])
    assert (r.slope, r.intercept, r.r2) == (0.0, 10.0, 1.0)         # constant y is fitted perfectly
    assert st.linear_regression([5, 6], [1, 3]).slope == 2.0


def test_uncorrelated_symmetric_data_has_zero_correlation():
    assert st.pearson([-2, -1, 0, 1, 2], [4, 1, 0, 1, 4]) == pytest.approx(0.0, abs=1e-15)
    assert st.covariance([-2, -1, 0, 1, 2], [4, 1, 0, 1, 4]) == pytest.approx(0.0, abs=1e-15)


# ================================================================================ numerical stability and exactness
def test_large_offset_data_does_not_lose_precision():
    xs = [1e9 + 4, 1e9 + 7, 1e9 + 13, 1e9 + 16]
    assert st.variance(xs) == pytest.approx(30.0, rel=1e-12)
    assert st.pvariance(xs) == pytest.approx(22.5, rel=1e-12)
    naive = (sum(x * x for x in xs) - sum(xs) ** 2 / 4) / 3
    assert abs(naive - 30.0) > 1.0
    ys = [1e12 + i * 1e-3 for i in range(1000)]
    assert st.mean(ys) == pytest.approx(exact_mean(ys), rel=1e-15)
    assert st.variance(ys) == pytest.approx(exact_var(ys, 1), rel=1e-6)


def test_huge_integers_are_exact():
    big = 10 ** 30
    xs = [big + 1, big + 2, big + 3, big + 4]
    assert st.variance(xs) == pytest.approx(5 / 3, rel=1e-14)
    assert st.mean(xs) == float(Fraction(4 * big + 10, 4))
    assert st.mean([2 ** 70, 2 ** 70 + 1]) == float(Fraction(2 ** 71 + 1, 2))
    assert st.median([2 ** 70, 2 ** 70 + 1]) == float(Fraction(2 ** 71 + 1, 2))


def test_sum_is_correctly_rounded_not_accumulated_with_drift():
    xs = [0.1] * 10 + [1e16, -1e16]
    assert st.mean(xs) == pytest.approx(1.0 / 12, rel=1e-15)
    assert st.mean([1e308, 1e308, -1e308, -1e308]) == 0.0
    assert st.mean([1e308, 1e308]) == 1e308
    assert st.mean([-1e308, -1e308]) == -1e308
    with pytest.raises(StatsError, match="finite float range"):
        st.mean([10 ** 400])


def test_standalone_whisper_statistics_import():
    from whisper_lang.vm.interpreter import run_source
    assert run_source('''
fn main():
    import stats
    return stats.mean([1, 2, 3])
''') == 2.0


def test_median_of_two_huge_floats_does_not_overflow():
    assert st.median([1.7e308, 1.7e308]) == 1.7e308
    assert st.median([-1.7e308, 1.7e308]) == 0.0


@pytest.mark.parametrize("seed", range(30))
def test_random_data_matches_statistics_module_and_exact_fractions(seed):
    rng = random.Random(seed)
    n = rng.randint(2, 300)
    kind = seed % 3
    xs = ([rng.randint(-10 ** 6, 10 ** 6) for _ in range(n)] if kind == 0 else
          [rng.uniform(-1e3, 1e3) for _ in range(n)] if kind == 1 else
          [rng.choice([1e8, 1e8 + 1, 1e8 + 2]) + rng.random() for _ in range(n)])
    assert st.mean(xs) == pytest.approx(exact_mean(xs), rel=1e-14, abs=1e-12)
    assert st.variance(xs) == pytest.approx(exact_var(xs, 1), rel=1e-9, abs=1e-9)
    assert st.pvariance(xs) == pytest.approx(exact_var(xs, 0), rel=1e-9, abs=1e-9)
    assert st.stdev(xs) == pytest.approx(pystats.stdev(xs), rel=1e-9)
    assert st.median(xs) == pytest.approx(pystats.median(xs), rel=1e-14)
    assert st.mean(xs) == pytest.approx(pystats.fmean(xs), rel=1e-13)


# ================================================================================ percentiles vs NumPy
@pytest.mark.parametrize("method,np_method", [("linear", "linear"), ("lower", "lower"), ("higher", "higher"),
                                              ("nearest", "nearest"), ("midpoint", "midpoint")])
def test_percentile_methods_match_numpy(method, np_method):
    rng = random.Random(11)
    for _ in range(60):
        n = rng.randint(1, 50)
        xs = [rng.randint(-100, 100) if rng.random() < 0.5 else rng.uniform(-100, 100) for _ in range(n)]
        for p in (0, 1, 5, 25, 33.3, 50, 66.7, 75, 90, 95, 99, 99.9, 100):
            assert st.percentile(xs, p, method) == pytest.approx(float(np.percentile(xs, p, method=np_method)), rel=1e-12, abs=1e-12), (n, p)


def test_nearest_rank_is_the_classic_definition():
    xs = [15, 20, 35, 40, 50]
    assert [st.percentile(xs, p, "nearest_rank") for p in (0, 5, 30, 40, 50, 100)] == [15.0, 15.0, 20.0, 20.0, 35.0, 50.0]
    big = list(range(1, 101))
    for p in range(1, 101):
        assert st.percentile(big, p, "nearest_rank") == float(p)


def test_percentile_edge_cases():
    assert st.percentile([7], 0) == st.percentile([7], 50) == st.percentile([7], 100) == 7.0
    assert st.percentile([5, 1, 3], 0) == 1.0 and st.percentile([5, 1, 3], 100) == 5.0         # unsorted input is fine
    assert st.percentile([1, 2], 50) == 1.5
    assert st.percentile(V.List((V.Int(3), V.Int(1), V.Int(2))), V.Int(50)) == 2.0
    data = [3, 1, 2]
    st.percentile(data, 50)
    assert data == [3, 1, 2]                                                                    # input is not mutated


def test_percentile_is_monotonic_in_p():
    rng = random.Random(4)
    xs = [rng.gauss(0, 10) for _ in range(500)]
    vals = [st.percentile(xs, p / 4) for p in range(0, 401)]
    assert vals == sorted(vals) and vals[0] == min(xs) and vals[-1] == max(xs)


def test_quantiles_match_statistics_inclusive_and_numpy():
    xs = [1, 3, 5, 7, 9, 11, 13, 15, 2, 4]
    assert st.quantiles(xs, 4) == pytest.approx(pystats.quantiles(xs, n=4, method="inclusive"), rel=1e-12)
    assert st.quantiles(xs, 10) == pytest.approx(pystats.quantiles(xs, n=10, method="inclusive"), rel=1e-12)
    assert st.quantiles(xs, 2) == [st.median(xs)]
    assert len(st.quantiles(xs, 5)) == 4
    for bad in (1, 0, -3, 2.5, True, "4"):
        with pytest.raises(StatsError) as e:
            st.quantiles(xs, bad)
        assert code(e) == "BAD_VALUE"
    with pytest.raises(StatsError) as e:
        st.quantiles(xs, 4, "bogus")
    assert code(e) == "BAD_METHOD"


@pytest.mark.parametrize("bad", [-0.001, 100.001, 101, -1, float("nan"), float("inf"), "50", None, True])
def test_bad_percent_is_rejected(bad):
    with pytest.raises(StatsError) as e:
        st.percentile([1, 2, 3], bad)
    assert code(e) == "BAD_PERCENT"


def test_bad_method_is_rejected():
    with pytest.raises(StatsError) as e:
        st.percentile([1, 2, 3], 50, "weibull")
    assert code(e) == "BAD_METHOD"


# ================================================================================ median / mode / min / max
def test_median_odd_even_and_types():
    assert st.median([3]) == 3.0 and st.median([1, 3, 2]) == 2.0 and st.median([4, 1, 3, 2]) == 2.5
    assert isinstance(st.median([1, 2, 3]), float) and isinstance(st.median([1, 2]), float)
    assert st.median([-5, -1]) == -3.0 and st.median([1.5, 2.5]) == 2.0


def test_mode_and_multimode():
    assert st.mode([1, 2, 2, 3, 3, 3]) == 3 and st.mode([2, 1, 1, 2]) == 1                 # ties -> smallest
    assert st.multimode([1, 2, 2, 3, 3]) == [2, 3] and st.multimode([5]) == [5]
    assert st.multimode([1, 1.0, 2]) == [1] and st.mode([0.5, 0.5, 1]) == 0.5
    assert st.mode([-1, -1, 4, 4]) == -1


def test_min_max_return_the_original_elements():
    assert (st.minimum([3, 1, 2]), st.maximum([3, 1, 2])) == (1, 3)
    assert (st.minimum([2.5, -1.5]), st.maximum([2.5, -1.5])) == (-1.5, 2.5) and isinstance(st.minimum([3, 1]), int)


# ================================================================================ regression / correlation vs numpy
@pytest.mark.parametrize("seed", range(25))
def test_regression_and_correlation_match_numpy(seed):
    rng = random.Random(100 + seed)
    n = rng.randint(3, 120)
    x = [rng.uniform(-50, 50) for _ in range(n)]
    slope, icpt = rng.uniform(-5, 5), rng.uniform(-20, 20)
    y = [slope * a + icpt + rng.gauss(0, 3) for a in x]
    r = st.linear_regression(x, y)
    ns, ni = np.polyfit(x, y, 1)
    assert r.slope == pytest.approx(ns, rel=1e-9, abs=1e-9) and r.intercept == pytest.approx(ni, rel=1e-9, abs=1e-9)
    corr = np.corrcoef(x, y)[0, 1]
    assert st.pearson(x, y) == pytest.approx(corr, rel=1e-9, abs=1e-12)
    assert r.r2 == pytest.approx(corr ** 2, rel=1e-8, abs=1e-12)
    assert st.covariance(x, y) == pytest.approx(np.cov(x, y)[0, 1], rel=1e-9, abs=1e-9)
    assert st.covariance(x, y, sample=False) == pytest.approx(np.cov(x, y, ddof=0)[0, 1], rel=1e-9, abs=1e-9)
    assert r.n == n and r.predict(0) == pytest.approx(r.intercept)


def test_regression_is_stable_for_large_offsets():
    x = [1e9 + i for i in range(100)]
    y = [2 * (1e9 + i) + 5 for i in range(100)]
    r = st.linear_regression(x, y)
    assert r.slope == pytest.approx(2.0, rel=1e-9) and st.pearson(x, y) == pytest.approx(1.0, abs=1e-12)


def test_correlation_is_symmetric_and_bounded_and_scale_invariant():
    rng = random.Random(8)
    x = [rng.gauss(0, 1) for _ in range(200)]
    y = [a * 0.3 + rng.gauss(0, 1) for a in x]
    assert st.pearson(x, y) == pytest.approx(st.pearson(y, x), abs=1e-15)
    assert -1 <= st.pearson(x, y) <= 1
    assert st.pearson([a * 1000 + 5 for a in x], y) == pytest.approx(st.pearson(x, y), abs=1e-12)
    assert st.pearson([-a for a in x], y) == pytest.approx(-st.pearson(x, y), abs=1e-12)


def test_zscores_have_mean_zero_and_unit_stdev():
    z = st.zscores([2, 4, 4, 4, 5, 5, 7, 9])
    assert st.mean(z) == pytest.approx(0, abs=1e-12) and st.stdev(z) == pytest.approx(1, abs=1e-12)
    assert st.mean(st.zscores([2, 4, 4, 4, 5, 5, 7, 9], sample=False)) == pytest.approx(0, abs=1e-12)
    assert st.pstdev(st.zscores([2, 4, 4, 4, 5, 5, 7, 9], sample=False)) == pytest.approx(1, abs=1e-12)


# ================================================================================ undefined results and bad input
def test_empty_and_too_short_inputs():
    for fn in (st.mean, st.median, st.mode, st.minimum, st.maximum, st.variance, st.stdev, st.pvariance, st.p50, st.summary):
        with pytest.raises(StatsError) as e:
            fn([])
        assert code(e) == "EMPTY", fn.__name__
    for fn in (st.variance, st.stdev):
        with pytest.raises(StatsError) as e:
            fn([5])
        assert code(e) == "NOT_ENOUGH_DATA"
    assert st.pvariance([5]) == 0.0 and st.pstdev([5]) == 0.0 and st.variance([5], sample=False) == 0.0
    for fn in (st.pearson, st.linear_regression, st.covariance):
        with pytest.raises(StatsError) as e:
            fn([1], [2])
        assert code(e) == "NOT_ENOUGH_DATA"


def test_zero_variance_is_an_error_not_nan():
    for fn in (st.pearson, st.linear_regression):
        with pytest.raises(StatsError) as e:
            fn([3, 3, 3], [1, 2, 3])
        assert code(e) == "ZERO_VARIANCE"
    with pytest.raises(StatsError) as e:
        st.pearson([1, 2, 3], [4, 4, 4])
    assert code(e) == "ZERO_VARIANCE"
    with pytest.raises(StatsError) as e:
        st.zscores([2, 2, 2])
    assert code(e) == "ZERO_VARIANCE"


def test_length_mismatch():
    for fn in (st.pearson, st.linear_regression, st.covariance):
        with pytest.raises(StatsError) as e:
            fn([1, 2, 3], [1, 2])
        assert code(e) == "LENGTH_MISMATCH"


@pytest.mark.parametrize("bad", [[1, "2"], [1, None], [1, True], [1, [2]], ["a"], [1, 2j], [object()]])
def test_non_numbers_are_rejected(bad):
    with pytest.raises(StatsError) as e:
        st.mean(bad)
    assert code(e) == "BAD_TYPE"


@pytest.mark.parametrize("bad", [[1, float("nan")], [float("inf")], [1, -float("inf")], [float("nan")] * 3])
def test_non_finite_values_are_rejected_everywhere(bad):
    for fn in (st.mean, st.median, st.variance, st.minimum, st.p95, st.summary):
        with pytest.raises(StatsError) as e:
            fn(bad)
        assert code(e) == "BAD_VALUE", fn.__name__
    with pytest.raises(StatsError):
        st.pearson(bad, [1, 2])


@pytest.mark.parametrize("bad", ["12345", b"123", None, 5, {"a": 1}, 3.5])
def test_non_sequences_are_rejected(bad):
    with pytest.raises(StatsError) as e:
        st.mean(bad)
    assert code(e) == "BAD_TYPE"


def test_generators_tuples_and_whisper_values_are_accepted():
    assert st.mean(x for x in [1, 2, 3]) == 2.0 and st.mean((1, 2, 3)) == 2.0 and st.mean(range(1, 4)) == 2.0
    assert st.mean(V.List((V.Int(1), V.Float(2.0), V.Int(3)))) == 2.0
    assert st.stdev(V.List((V.Float(1.0), V.Float(3.0)))) == pytest.approx(math.sqrt(2))
    assert st.pearson(V.List((V.Int(1), V.Int(2), V.Int(3))), (2, 4, 6)) == pytest.approx(1.0)


def test_error_messages_name_the_problem():
    with pytest.raises(StatsError) as e:
        st.mean([1, 2, "x"])
    assert "data[2]" in str(e.value) and "str" in str(e.value)
    with pytest.raises(StatsError) as e:
        st.pearson([1, 2], [1, 2, 3])
    assert "2" in str(e.value) and "3" in str(e.value)


# ================================================================================ summary / streaming
def test_summary_fields():
    s = st.summary([4, 1, 3, 2, 5])
    assert s == {"count": 5, "mean": 3.0, "median": 3.0, "min": 1, "max": 5, "stdev": pytest.approx(math.sqrt(2.5)),
                 "p50": 3.0, "p95": pytest.approx(4.8), "p99": pytest.approx(4.96)}
    assert st.summary([7])["stdev"] is None and st.summary([7])["p99"] == 7.0


@pytest.mark.parametrize("seed", range(10))
def test_running_stats_match_batch_statistics(seed):
    rng = random.Random(500 + seed)
    xs = [rng.gauss(1e6, 50) for _ in range(rng.randint(2, 2000))]
    rs = RunningStats().extend(xs)
    assert rs.n == len(xs) and rs.mean == pytest.approx(st.mean(xs), rel=1e-12)
    assert rs.variance() == pytest.approx(st.variance(xs), rel=1e-6) and rs.stdev(sample=False) == pytest.approx(st.pstdev(xs), rel=1e-6)
    assert (rs.min, rs.max) == (min(xs), max(xs))


def test_running_stats_merge_equals_one_pass_and_is_order_independent():
    rng = random.Random(9)
    xs = [rng.uniform(-100, 100) for _ in range(1000)]
    whole = RunningStats().extend(xs)
    parts = [RunningStats().extend(xs[i:i + 137]) for i in range(0, 1000, 137)]
    merged = parts[0]
    for p in parts[1:]:
        merged = merged.merge(p)
    rev = parts[-1]
    for p in reversed(parts[:-1]):
        rev = rev.merge(p)
    for m in (merged, rev):
        assert m.n == 1000 and m.mean == pytest.approx(whole.mean, rel=1e-12) and m.variance() == pytest.approx(whole.variance(), rel=1e-9)
        assert (m.min, m.max) == (whole.min, whole.max)
    empty = RunningStats()
    assert empty.merge(whole).mean == pytest.approx(whole.mean) and whole.merge(empty).n == 1000
    assert empty.merge(RunningStats()).n == 0


def test_running_stats_errors():
    rs = RunningStats()
    with pytest.raises(StatsError) as e:
        rs.mean
    assert code(e) == "EMPTY"
    rs.update(5)
    with pytest.raises(StatsError) as e:
        rs.variance()
    assert code(e) == "NOT_ENOUGH_DATA" and rs.variance(sample=False) == 0.0
    for bad in ("x", None, True, float("nan")):
        with pytest.raises(StatsError):
            rs.update(bad)
    assert rs.n == 1


# ================================================================================ registry surface
def test_exports_cover_the_whisper_surface():
    for name in ("mean", "median", "stdev", "p50", "p95", "p99", "linear_regression", "pearson", "percentile", "summary"):
        assert name in st.EXPORTS and callable(st.EXPORTS[name])


def test_input_is_never_mutated_by_any_function():
    data = [5, 3, 9, 1, 7]
    snap = list(data)
    for fn in (st.mean, st.median, st.mode, st.variance, st.stdev, st.p95, st.summary, st.zscores, st.minimum):
        fn(data)
    st.pearson(data, snap)
    st.linear_regression(data, snap[::-1])
    assert data == snap


def test_self_demo_prints_pass_token(capsys):
    assert st.main([]) == 0
    assert st.PASS_TOKEN in capsys.readouterr().out


def test_script_runs_directly_despite_a_sibling_collections_module():
    """The smoke step executes the file as a script; stdlib/collections.py must not shadow Python's collections."""
    import subprocess
    r = subprocess.run([sys.executable, str(ROOT / "whisper_lang" / "stdlib" / "stats_lib.py")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-500:]
    assert st.PASS_TOKEN in r.stdout


def main() -> int:
    rc = int(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
    if rc == 0:
        print("WHISP-326 PASS: statistics library - matches analytical, exact-fraction, statistics and NumPy references (pytest suite green)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
