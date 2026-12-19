"""WHISP-083 acceptance tests: math & numeric stdlib utilities.

Acceptance: "pytest tests/test_whisp_083_math.py matches reference floating-point values."

Every expected value here comes from an independent source -- the host ``math`` module, the
``statistics`` module, hard-coded decimal constants computed by hand, or exact integer
arithmetic -- never from the implementation under test.  Error behaviour is asserted by the
stable ``MathError.code`` so a silent NaN or a wrapped integer fails the suite.
"""
import math
import statistics
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `python tests/...py` works

from whisper_lang.stdlib import math_lib as m
from whisper_lang.stdlib.math_lib import MathError

REAL_GRID = [-7.5, -3.0, -1.25, -0.5, -1e-9, 0.0, 1e-9, 0.25, 0.5, 1.0, 2.0, 3.0, 7.5, 100.0, 1e6]


def _codes(fn, *args, **kwargs):
    with pytest.raises(MathError) as info:
        fn(*args, **kwargs)
    return info.value.code


# ---------------------------------------------------------------- trig & angles
def test_trig_matches_math_module_on_a_real_grid():
    for x in REAL_GRID:
        assert m.sin(x) == math.sin(x)
        assert m.cos(x) == math.cos(x)
        assert m.tan(x) == math.tan(x)
        assert m.atan(x) == math.atan(x)
        assert m.tanh(x) == math.tanh(x)
        if abs(x) <= 20:                       # beyond ~710 sinh/cosh leave the double range
            assert m.sinh(x) == math.sinh(x)
            assert m.cosh(x) == math.cosh(x)


def test_inverse_trig_and_known_angles():
    for x in (-1.0, -0.75, -0.5, 0.0, 0.3, 0.5, 0.75, 1.0):
        assert m.asin(x) == math.asin(x)
        assert m.acos(x) == math.acos(x)
    assert abs(m.sin(m.rad(30)) - 0.5) < 1e-15
    assert abs(m.cos(m.rad(60)) - 0.5) < 1e-15
    assert abs(m.rad(180) - math.pi) < 1e-15
    assert m.deg(math.pi) == 180.0
    assert m.atan2(1.0, 1.0) == math.pi / 4
    assert m.atan2(-1.0, -1.0) == -3 * math.pi / 4


def test_trig_domain_errors_are_typed_not_nan():
    assert _codes(m.asin, 1.0000001) == "DOMAIN"
    assert _codes(m.acos, -1.5) == "DOMAIN"
    assert _codes(m.tan, math.pi / 2) == "DOMAIN"
    assert _codes(m.atan2, 0.0, 0.0) == "DOMAIN"
    assert _codes(m.sin, float("nan")) == "BAD_VALUE"
    assert _codes(m.cos, "0.5") == "BAD_TYPE"
    assert _codes(m.cos, True) == "BAD_TYPE"


# ---------------------------------------------------------------- roots, powers, logs
def test_roots_and_powers_match_reference():
    for x in (0.0, 1e-12, 0.25, 1.0, 2.0, 9.0, 1024.0, 1e6):
        assert m.sqrt(x) == math.sqrt(x)
        assert m.pow(x, 2.5) == math.pow(x, 2.5)
    assert m.cbrt(27.0) == pytest.approx(3.0, abs=1e-15)
    assert m.cbrt(-27.0) == pytest.approx(-3.0, abs=1e-15)
    assert m.hypot(3.0, 4.0) == 5.0
    assert m.hypot(1e200, 1e200) == math.hypot(1e200, 1e200)
    assert m.square(1.5) == 2.25
    assert m.pow_int(2, 40) == 1099511627776
    assert m.is_pow2(1024) is True
    assert m.is_pow2(1023) is False and m.is_pow2(0) is False and m.is_pow2(-4) is False


def test_root_and_power_errors():
    assert _codes(m.sqrt, -1.0) == "DOMAIN"
    assert _codes(m.pow, 0.0, -1.0) == "DIVIDE_BY_ZERO"
    assert _codes(m.pow, -8.0, 1 / 3) == "DOMAIN"
    assert _codes(m.pow_int, 2, 63) == "OVERFLOW"
    assert _codes(m.pow_int, 2, -1) == "BAD_VALUE"
    assert m.pow(0.0, 0.0) == 1.0


def test_logs_match_reference_including_tiny_arguments():
    for x in (1e-12, 0.5, 1.0, math.e, 10.0, 1024.0, 1e12):
        assert m.log(x) == pytest.approx(math.log(x), rel=1e-15)
        assert m.log2(x) == pytest.approx(math.log2(x), rel=1e-15)
        assert m.log10(x) == pytest.approx(math.log10(x), rel=1e-15)
    assert m.log2(1024) == 10.0
    assert m.log1p(1e-16) == math.log1p(1e-16)
    assert m.expm1(1e-16) == math.expm1(1e-16)
    assert m.exp(0.0) == 1.0
    assert m.exp(709.0) == math.exp(709.0)          # finite but huge: must not silently overflow
    assert _codes(m.log, 0.0) == "DIVIDE_BY_ZERO"
    assert _codes(m.log, -2.0) == "DOMAIN"
    assert _codes(m.log1p, -1.0) == "DIVIDE_BY_ZERO"
    assert _codes(m.exp, 710.0) == "OVERFLOW"
    assert _codes(m.sinh, 1e6) == "OVERFLOW"


# ---------------------------------------------------------------- clamping & interpolation
def test_clamp_lerp_smoothstep_values():
    assert m.clamp(5, 0, 10) == 5.0
    assert m.clamp(-1, 0, 10) == 0.0
    assert m.clamp(11, 0, 10) == 10.0
    assert m.clamp01(1.5) == 1.0 and m.clamp01(-0.5) == 0.0
    assert m.lerp(10.0, 20.0, 0.25) == 12.5
    assert m.lerp(1e16, 1e16 + 2, 0.5) == 1e16 + 1
    assert m.smoothstep(0, 1, 0.0) == 0.0 and m.smoothstep(0, 1, 1.0) == 1.0
    assert m.smoothstep(0, 1, 0.5) == 0.5
    assert m.smoothstep(2, 4, 3) == 0.5
    assert m.smoothstep(0, 1, -5) == 0.0 and m.smoothstep(0, 1, 5) == 1.0
    assert m.sign(-3.5) == -1 and m.sign(0.0) == 0 and m.sign(2) == 1
    assert m.signum_zero(0.0) == 1 and m.signum_zero(-0.0) == 1 and m.signum_zero(-1.0) == -1


def test_clamp_lerp_reject_bad_ranges():
    assert _codes(m.clamp, 1, 10, 0) == "BAD_VALUE"
    assert _codes(m.lerp, 0, 1, 1.5) == "BAD_VALUE"
    assert _codes(m.smoothstep, 2, 2, 3) == "BAD_VALUE"


def test_min_max_and_arg_extrema():
    assert m.min_of(3, 1, 2) == 1
    assert m.max_of([3, 1, 9, 2]) == 9
    assert m.min_of([-1.5, -1.25]) == -1.5
    assert m.argmin([3, 1, 1, 2]) == 1        # earliest index on ties
    assert m.argmax([3, 9, 9, 1]) == 1
    assert _codes(m.min_of, []) == "EMPTY"
    assert _codes(m.max_of, []) == "EMPTY"
    assert _codes(m.argmin, []) == "EMPTY"
    assert _codes(m.max_of, "abc") == "BAD_TYPE"


# ---------------------------------------------------------------- statistics
SAMPLE = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
WIDE = [1e9 + 1, 1e9 + 2, 1e9 + 3, 1e9 + 4]      # variance must survive a huge mean


def test_reductions_against_statistics_module():
    assert m.mean(SAMPLE) == statistics.fmean(SAMPLE) == 5.0
    assert m.median(SAMPLE) == statistics.median(SAMPLE) == 4.5
    assert m.median([5.0, 1.0, 3.0]) == 3.0
    assert m.mode(SAMPLE) == statistics.mode(SAMPLE) == 4.0
    assert m.range_of(SAMPLE) == 7.0
    assert m.product([1.5, 2.0, 4.0]) == 12.0
    assert m.fsum([0.1] * 10) == 1.0
    assert m.fsum([1e100, 1.0, -1e100]) == 1.0


def test_variance_and_stddev_match_reference_definitions():
    assert m.variance(SAMPLE, ddof=0) == statistics.pvariance(SAMPLE)
    assert m.variance(SAMPLE) == statistics.variance(SAMPLE)
    assert m.stddev(SAMPLE, ddof=0) == statistics.pstdev(SAMPLE)
    assert m.stddev(SAMPLE) == statistics.stdev(SAMPLE)
    assert math.isclose(m.stddev(SAMPLE, ddof=0), 2.0, abs_tol=1e-12)
    # The shifted-mean algorithm keeps all four significant digits a naive E[x^2]-E[x]^2 loses.
    assert m.variance(WIDE, ddof=0) == pytest.approx(1.25, abs=1e-12)
    assert _codes(m.variance, SAMPLE, ddof=99) == "BAD_VALUE"
    assert _codes(m.variance, []) == "EMPTY"


def test_quantile_matches_linear_interpolation_reference():
    data = [1.0, 2.0, 3.0, 4.0]
    expected = {0.0: 1.0, 0.25: 1.75, 0.5: 2.5, 0.75: 3.25, 1.0: 4.0}
    for q, value in expected.items():
        assert m.quantile(data, q) == pytest.approx(value, abs=1e-12)
    assert m.quantile(SAMPLE, 0.5) == statistics.median(SAMPLE)
    for q in (0.1, 0.33, 0.9):
        assert m.quantile(SAMPLE, q) == pytest.approx(statistics.quantiles(SAMPLE, n=100, method="inclusive")[int(q * 100) - 1], abs=1e-9)
    assert m.quantile([7.0], 0.3) == 7.0
    assert _codes(m.quantile, data, 1.5) == "BAD_VALUE"
    assert _codes(m.quantile, [], 0.5) == "EMPTY"


# ---------------------------------------------------------------- comparison & rounding
def test_is_close_semantics():
    assert m.is_close(0.1 + 0.2, 0.3) is True
    assert m.is_close(1e-10, 0.0) is False
    assert m.is_close(1e-10, 0.0, abs_tol=1e-9) is True
    assert m.is_close(1e12, 1e12 + 1) is True           # relative tolerance covers it
    assert m.is_close(1.0, 2.0) is False
    assert _codes(m.is_close, 1, 1, -1e-9) == "BAD_VALUE"


def test_rounding_is_half_even_and_digit_aware():
    for value, expected in ((0.5, 0), (1.5, 2), (2.5, 2), (3.5, 4), (-0.5, 0), (-2.5, -2), (7.4, 7)):
        assert m.round_half_even(value) == expected
    assert m.round_to(2.675, 2) == round(2.675, 2)
    assert m.round_to(1.005, 2) == round(1.005, 2)
    assert m.floor_to(3.789, 2) == 3.78
    assert m.ceil_to(3.781, 2) == 3.79
    assert m.trunc_to(-3.789, 2) == -3.78
    assert _codes(m.round_to, 1.0, 16) == "BAD_VALUE"
    assert _codes(m.round_half_even, float("inf")) == "BAD_VALUE"


# ---------------------------------------------------------------- exact integer helpers
def test_gcd_lcm_factorial_binomial_are_exact():
    assert m.gcd(48, 18) == 6 and m.gcd(-48, 18) == 6 and m.gcd(0, 0) == 0
    assert m.lcm(21, 6) == 42 and m.lcm(0, 5) == 0
    assert [m.factorial(n) for n in range(8)] == [1, 1, 2, 6, 24, 120, 720, 5040]
    assert m.factorial(20) == 2432902008176640000
    assert m.binomial(10, 3) == 120 and m.binomial(30, 15) == 155117520
    assert m.binomial(5, 9) == 0 and m.binomial(5, -1) == 0
    assert _codes(m.factorial, 21) == "OVERFLOW"
    assert _codes(m.factorial, -1) == "BAD_VALUE"
    assert _codes(m.binomial, 67, 2) == "OVERFLOW"
    assert _codes(m.lcm, 2 ** 62, 3) == "OVERFLOW"


# ---------------------------------------------------------------- checked conversions
def test_to_int_modes_and_bounds():
    assert m.to_int(3.9) == 3
    assert m.to_int(-3.9) == -3
    assert m.to_int(3.5, mode="round") == 4
    assert m.to_int(3.5, mode="floor") == 3
    assert m.to_int(-3.5, mode="ceil") == -3
    assert m.to_int(7) == 7
    assert m.to_int(9.9, low=0, high=10) == 9
    assert _codes(m.to_int, 12.0, "trunc", 0, 10) == "OVERFLOW"
    assert _codes(m.to_int, -1.0, "trunc", 0, 10) == "OVERFLOW"
    assert _codes(m.to_int, float("nan")) == "BAD_VALUE"
    assert _codes(m.to_int, float("inf")) == "BAD_VALUE"
    assert _codes(m.to_int, 3.5, "sideways") == "BAD_VALUE"
    assert _codes(m.to_u64, -1) == "OVERFLOW"
    assert m.to_u64(2 ** 64 - 1) == 18446744073709551615
    assert _codes(m.to_i64, 2 ** 63) == "OVERFLOW"


def test_to_f32_and_to_f64_rounding():
    assert m.to_f32(0.1) == 0.10000000149011612
    assert m.to_f32(1.0) == 1.0
    assert m.to_f32(16777217.0) == 16777216.0          # nearest single-precision neighbour
    assert _codes(m.to_f32, 1e40) == "OVERFLOW"
    assert m.to_f64(3) == 3.0 and isinstance(m.to_f64(3), float)
    assert _codes(m.to_f64, float("nan")) == "BAD_VALUE"
    assert _codes(m.to_f64, 10 ** 400) == "OVERFLOW"


# ---------------------------------------------------------------- surface & smoke
def test_exports_cover_every_public_helper():
    assert m.PASS_TOKEN == "WHISP-083 PASS"
    for name in m.__all__:
        if name in {"MathError", "PASS_TOKEN", "I64_MIN", "I64_MAX", "U64_MAX", "checked", "EXPORTS"}:
            continue
        assert callable(getattr(m, name)), name
    # every Whisper-facing name has to be in EXPORTS, minus the conversion guards
    assert set(m.EXPORTS) == set(m.__all__) - {"PASS_TOKEN", "I64_MIN", "I64_MAX", "U64_MAX", "checked", "EXPORTS"}
    assert m.EXPORTS["sqrt"](9.0) == 3.0


def test_checked_wrapper_returns_none_instead_of_raising():
    assert m.checked(m.sqrt)(-4.0) is None
    assert m.checked(m.sqrt)(16.0) == 4.0
    assert m.checked(m.median)([]) is None
    assert m.checked(m.quantile)([1.0], 2.0) is None


def test_module_main_runs_and_prints_pass_token(capsys):
    assert m.main([]) == 0
    assert "WHISP-083 PASS" in capsys.readouterr().out


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
