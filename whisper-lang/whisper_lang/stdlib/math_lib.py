"""Whisper stdlib: math & numeric utilities (WHISP-083).

``trig``, ``exp``/``log``, ``pow``, ``clamp``, ``min``/``max``, ``stats`` and checked
numeric conversions -- the numeric surface a Whisper program gets without importing
anything from the host.

Design rules (so the Python reference and the future native mirror agree bit for bit):

* **No silent NaN.**  Every function that can leave its domain raises ``MathError`` with a
  stable ``code`` (``BAD_TYPE``, ``BAD_VALUE``, ``DOMAIN``, ``DIVIDE_BY_ZERO``, ``OVERFLOW``,
  ``EMPTY``).  ``NaN`` in an argument is ``BAD_VALUE``, not a result.  Every raiser also has a
  ``checked_*`` twin returning ``None`` (Whisper's ``Option``) so callers never need exceptions.
* **Exact integer math where it matters.**  ``gcd``/``lcm``/``factorial``/``binomial`` and
  ``round_half_even`` are exact; ``pow_int`` is exact for small exponents and checked on
  overflow instead of silently becoming a float.
* **Stable reductions.**  ``sum`` uses compensated (Neumaier) summation, so
  ``sum([0.1] * 10) == 1.0`` exactly, and ``variance``/``stddev`` use the two-pass
  shifted-mean algorithm rather than the cancellation-prone ``E[x^2] - E[x]^2`` form.
* **Documented statistics.**  ``quantile`` is the linear-interpolation definition
  (``h = (n-1)q``, interpolate between neighbours), the same one NumPy, R's type 7 and
  Python's ``statistics`` use, so results are reproducible elsewhere.  ``variance``/``stddev``
  default to the *sample* (``n-1``) denominator and take ``ddof=0`` for the population form.
* **Conversions are checked, not wrapped.**  ``to_int`` refuses NaN/infinity and anything
  outside the target width instead of returning a garbage value; ``to_f32`` rounds through
  the IEEE-754 single-precision grid and reports ``OVERFLOW`` on values that become infinity.

Whisper-facing surface is listed in ``EXPORTS`` for the stdlib registry.
"""
from __future__ import annotations

import math as _math
import sys
from decimal import Decimal, ROUND_CEILING, ROUND_DOWN, ROUND_FLOOR, ROUND_HALF_EVEN, localcontext
from typing import Any, Iterable, Optional, Sequence

__all__ = [
    "MathError", "PASS_TOKEN", "I64_MIN", "I64_MAX", "U64_MAX",
    "deg", "rad", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh",
    "sqrt", "cbrt", "hypot", "exp", "expm1", "log", "log2", "log10", "log1p",
    "pow", "pow_int", "square", "is_pow2",
    "clamp", "clamp01", "lerp", "smoothstep", "sign", "signum_zero",
    "min_of", "max_of", "argmin", "argmax",
    "mean", "fsum", "product", "median", "range_of", "variance", "stddev", "quantile", "mode",
    "is_close", "round_half_even", "round_to", "floor_to", "ceil_to", "trunc_to",
    "gcd", "lcm", "factorial", "binomial",
    "to_int", "to_u64", "to_i64", "to_f32", "to_f64",
    "checked", "EXPORTS",
]

PASS_TOKEN = "WHISP-083 PASS"
I64_MIN, I64_MAX = -(1 << 63), (1 << 63) - 1
U64_MAX = (1 << 64) - 1
_F32 = __import__("struct").Struct("<f")
_F32_MAX = 3.4028234663852886e38


class MathError(ValueError):
    """Misuse of a numeric helper.  ``code`` is stable: BAD_TYPE, BAD_VALUE, DOMAIN,
    DIVIDE_BY_ZERO, OVERFLOW, EMPTY."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code, self.detail = code, message


# ---------------------------------------------------------------- argument guards
def _num(value: Any, what: str = "argument") -> float:
    """Coerce ``value`` to a finite float, or raise.  ``bool`` is not a number here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MathError("BAD_TYPE", f"{what} must be a number, got {type(value).__name__}")
    try:
        f = float(value)
    except OverflowError:
        raise MathError("OVERFLOW", f"{what} {value!r} does not fit in a double") from None
    if _math.isnan(f):
        raise MathError("BAD_VALUE", f"{what} is NaN")
    return f


def _bound(value: Any, what: str) -> int:
    """Validate a numeric bound of any width (``to_u64`` needs bounds above 2**63)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MathError("BAD_TYPE", f"{what} must be an integer, got {type(value).__name__}")
    if isinstance(value, float):
        if not _math.isfinite(value) or value != _math.trunc(value):
            raise MathError("BAD_VALUE", f"{what} must be a whole number, got {value!r}")
        return int(value)
    return int(value)


def _int(value: Any, what: str = "argument") -> int:
    """Coerce an exact, in-range integer argument to ``int`` (floats must be whole)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MathError("BAD_TYPE", f"{what} must be an integer, got {type(value).__name__}")
    if isinstance(value, float):
        if not _math.isfinite(value) or value != _math.trunc(value):
            raise MathError("BAD_VALUE", f"{what} must be a whole number, got {value!r}")
        value = int(value)
    if value < I64_MIN or value > I64_MAX:
        raise MathError("OVERFLOW", f"{what} {value} does not fit in a signed 64-bit integer")
    return value


def _finite(x: float, code: str, what: str) -> float:
    if _math.isinf(x):
        raise MathError(code, f"{what} overflowed the double range")
    return x


def _guarded(fn, x: float, what: str) -> float:
    """Run a libm call, turning its ``OverflowError`` into our ``OVERFLOW`` code."""
    try:
        return _finite(fn(x), "OVERFLOW", what)
    except OverflowError:
        raise MathError("OVERFLOW", f"{what} overflowed the double range") from None


def checked(fn):
    """Decorate a helper so it returns ``None`` instead of raising ``MathError``."""

    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except MathError:
            return None

    wrapper.__name__ = "checked_" + getattr(fn, "__name__", "fn")
    wrapper.__doc__ = f"``{getattr(fn, '__name__', 'fn')}`` returning ``None`` instead of raising."
    wrapper.__wrapped__ = fn
    return wrapper


# ---------------------------------------------------------------- angles & trig
def deg(radians: float) -> float:
    """Radians to degrees."""
    return _num(radians, "radians") * (180.0 / _math.pi)


def rad(degrees: float) -> float:
    """Degrees to radians."""
    return _num(degrees, "degrees") * (_math.pi / 180.0)


def sin(x: float) -> float:
    return _math.sin(_num(x, "x"))


def cos(x: float) -> float:
    return _math.cos(_num(x, "x"))


def tan(x: float) -> float:
    """Tangent; ``DOMAIN`` at odd multiples of pi/2 where it is undefined."""
    x = _num(x, "x")
    # cos(x) is exactly 0 only at the representable poles; guard the neighbourhood too so a
    # caller never receives a 1e16 magnitude as if it were a real tangent.
    if abs(_math.cos(x)) < 1e-15:
        raise MathError("DOMAIN", f"tan is undefined at x={x!r} (odd multiple of pi/2)")
    return _math.tan(x)


def asin(x: float) -> float:
    x = _num(x, "x")
    if not -1.0 <= x <= 1.0:
        raise MathError("DOMAIN", f"asin needs -1 <= x <= 1, got {x!r}")
    return _math.asin(x)


def acos(x: float) -> float:
    x = _num(x, "x")
    if not -1.0 <= x <= 1.0:
        raise MathError("DOMAIN", f"acos needs -1 <= x <= 1, got {x!r}")
    return _math.acos(x)


def atan(x: float) -> float:
    return _math.atan(_num(x, "x"))


def atan2(y: float, x: float) -> float:
    """Angle of the vector ``(x, y)``; the origin is ``(0, 0)`` and therefore undefined."""
    y, x = _num(y, "y"), _num(x, "x")
    if y == 0.0 and x == 0.0:
        raise MathError("DOMAIN", "atan2(0, 0) has no angle")
    return _math.atan2(y, x)


def sinh(x: float) -> float:
    return _guarded(_math.sinh, _num(x, "x"), "sinh")


def cosh(x: float) -> float:
    return _guarded(_math.cosh, _num(x, "x"), "cosh")


def tanh(x: float) -> float:
    return _math.tanh(_num(x, "x"))


# ---------------------------------------------------------------- powers, roots, logs
def sqrt(x: float) -> float:
    x = _num(x, "x")
    if x < 0.0:
        raise MathError("DOMAIN", f"sqrt needs x >= 0, got {x!r}")
    return _math.sqrt(x)


def cbrt(x: float) -> float:
    """Real cube root, defined for negatives (``math.cbrt`` semantics)."""
    x = _num(x, "x")
    return _math.copysign(abs(x) ** (1.0 / 3.0), x)


def hypot(*values: float) -> float:
    if not values:
        raise MathError("BAD_VALUE", "hypot needs at least one argument")
    return _math.hypot(*(_num(v, "value") for v in values))


def exp(x: float) -> float:
    return _guarded(_math.exp, _num(x, "x"), "exp")


def expm1(x: float) -> float:
    return _guarded(_math.expm1, _num(x, "x"), "expm1")


def _log_arg(x: float, base: str) -> float:
    x = _num(x, "x")
    if x < 0.0:
        raise MathError("DOMAIN", f"{base} needs x > 0, got {x!r}")
    if x == 0.0:
        raise MathError("DIVIDE_BY_ZERO", f"{base}(0) is negative infinity")
    return x


def log(x: float) -> float:
    return _math.log(_log_arg(x, "log"))


def log2(x: float) -> float:
    return _math.log2(_log_arg(x, "log2"))


def log10(x: float) -> float:
    return _math.log10(_log_arg(x, "log10"))


def log1p(x: float) -> float:
    """``log(1 + x)``, accurate for tiny ``x``; ``DOMAIN`` below -1."""
    x = _num(x, "x")
    if x < -1.0:
        raise MathError("DOMAIN", f"log1p needs x >= -1, got {x!r}")
    if x == -1.0:
        raise MathError("DIVIDE_BY_ZERO", "log1p(-1) is negative infinity")
    return _math.log1p(x)


def pow(base: float, exponent: float) -> float:
    """``base ** exponent`` with the total-function corners spelled out."""
    base, exponent = _num(base, "base"), _num(exponent, "exponent")
    if base == 0.0 and exponent < 0.0:
        raise MathError("DIVIDE_BY_ZERO", f"0 ** {exponent!r} is a division by zero")
    if base < 0.0 and exponent != _math.trunc(exponent):
        raise MathError("DOMAIN", f"negative base {base!r} to fractional power {exponent!r} is not real")
    return _finite(_math.pow(base, exponent), "OVERFLOW", "pow")


def pow_int(base: int, exponent: int) -> int:
    """Exact integer power, checked against the signed 64-bit range."""
    base = _int(base, "base")
    exponent = _int(exponent, "exponent")
    if exponent < 0:
        raise MathError("BAD_VALUE", f"pow_int needs a non-negative exponent, got {exponent}")
    result = base ** exponent
    if result < I64_MIN or result > I64_MAX:
        raise MathError("OVERFLOW", f"{base} ** {exponent} does not fit in a signed 64-bit integer")
    return result


def square(x: float) -> float:
    x = _num(x, "x")
    return _finite(x * x, "OVERFLOW", "square")


def is_pow2(value: int) -> bool:
    """True for 1, 2, 4, 8, ... (positive powers of two only)."""
    value = _int(value, "value")
    return value > 0 and (value & (value - 1)) == 0


# ---------------------------------------------------------------- interpolation & clamping
def clamp(value: float, low: float, high: float) -> float:
    """``value`` confined to ``[low, high]``; a reversed range is a mistake, not a swap."""
    value, low, high = _num(value, "value"), _num(low, "low"), _num(high, "high")
    if low > high:
        raise MathError("BAD_VALUE", f"clamp needs low <= high, got low={low!r} high={high!r}")
    return low if value < low else high if value > high else value


def clamp01(value: float) -> float:
    return clamp(value, 0.0, 1.0)


def lerp(a: float, b: float, t: float) -> float:
    """Linear interpolation ``a + (b - a) * t`` without allowing ``t`` outside ``[0, 1]``."""
    a, b, t = _num(a, "a"), _num(b, "b"), _num(t, "t")
    if not 0.0 <= t <= 1.0:
        raise MathError("BAD_VALUE", f"lerp needs 0 <= t <= 1, got t={t!r}")
    return a + (b - a) * t


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    """Hermite interpolation with zero slope at both edges; ``edge0 == edge1`` is refused."""
    edge0, edge1, x = _num(edge0, "edge0"), _num(edge1, "edge1"), _num(x, "x")
    if edge0 == edge1:
        raise MathError("BAD_VALUE", "smoothstep needs edge0 != edge1")
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sign(value: float) -> int:
    """-1, 0 or 1 for negative, zero and positive input."""
    value = _num(value, "value")
    return 0 if value == 0.0 else (1 if value > 0.0 else -1)


def signum_zero(value: float) -> int:
    """Like ``sign`` but zero counts as positive (``+0``); -0.0 stays zero."""
    return 1 if sign(value) >= 0 else -1


# ---------------------------------------------------------------- min/max & extrema
def _seq(values: Any, what: str = "values") -> Sequence[Any]:
    if isinstance(values, (str, bytes, bytearray)):
        raise MathError("BAD_TYPE", f"{what} must be numbers, not {type(values).__name__}")
    try:
        return list(values)
    except TypeError:
        raise MathError("BAD_TYPE", f"{what} must be iterable, got {type(values).__name__}") from None


def min_of(*values: Any) -> float:
    """Minimum of a sequence or of the arguments; an empty input is ``EMPTY``."""
    items = list(values[0]) if len(values) == 1 and not isinstance(values[0], (int, float)) else list(values)
    if not items:
        raise MathError("EMPTY", "min_of needs at least one value")
    return min(_num(v, "value") for v in items)


def max_of(*values: Any) -> float:
    items = list(values[0]) if len(values) == 1 and not isinstance(values[0], (int, float)) else list(values)
    if not items:
        raise MathError("EMPTY", "max_of needs at least one value")
    return max(_num(v, "value") for v in items)


def argmin(values: Iterable[Any]) -> int:
    """Index of the first minimum (ties keep the earliest index)."""
    items = _seq(values)
    if not items:
        raise MathError("EMPTY", "argmin needs at least one value")
    nums = [_num(v, "value") for v in items]
    return min(range(len(nums)), key=lambda i: (nums[i], i))


def argmax(values: Iterable[Any]) -> int:
    items = _seq(values)
    if not items:
        raise MathError("EMPTY", "argmax needs at least one value")
    nums = [_num(v, "value") for v in items]
    return max(range(len(nums)), key=lambda i: (nums[i], -i))


# ---------------------------------------------------------------- reductions & statistics
def fsum(values: Iterable[Any]) -> float:
    """Compensated (Neumaier) sum: ``fsum([0.1] * 10) == 1.0``."""
    total = 0.0
    compensation = 0.0
    for v in _seq(values):
        x = _num(v, "value")
        t = total + x
        if abs(total) >= abs(x):
            compensation += (total - t) + x
        else:
            compensation += (x - t) + total
        total = t
    return _finite(total + compensation, "OVERFLOW", "fsum")


def mean(values: Iterable[Any]) -> float:
    items = _seq(values)
    if not items:
        raise MathError("EMPTY", "mean needs at least one value")
    return fsum(items) / len(items)


def product(values: Iterable[Any]) -> float:
    items = _seq(values)
    if not items:
        raise MathError("EMPTY", "product needs at least one value")
    result = 1.0
    for v in items:
        result *= _num(v, "value")
        if _math.isinf(result):
            raise MathError("OVERFLOW", "product overflowed the double range")
    return result


def median(values: Iterable[Any]) -> float:
    items = sorted(_num(v, "value") for v in _seq(values))
    if not items:
        raise MathError("EMPTY", "median needs at least one value")
    mid = len(items) // 2
    if len(items) % 2:
        return items[mid]
    return (items[mid - 1] + items[mid]) / 2.0


def range_of(values: Iterable[Any]) -> float:
    """``max - min``; empty input is ``EMPTY``."""
    items = _seq(values)
    if not items:
        raise MathError("EMPTY", "range_of needs at least one value")
    nums = [_num(v, "value") for v in items]
    return max(nums) - min(nums)


def variance(values: Iterable[Any], ddof: int = 1) -> float:
    """Two-pass shifted-mean variance.  ``ddof=1`` (default) is the sample form, ``ddof=0`` the
    population form.  ``n - ddof <= 0`` is ``BAD_VALUE``."""
    items = _int(ddof, "ddof")
    nums = [_num(v, "value") for v in _seq(values)]
    n = len(nums)
    if n == 0:
        raise MathError("EMPTY", "variance needs at least one value")
    if n - items <= 0:
        raise MathError("BAD_VALUE", f"variance with ddof={items} needs more than {items} values")
    mu = fsum(nums) / n
    acc = 0.0
    for v in nums:
        d = v - mu
        acc += d * d
    return acc / (n - items)


def stddev(values: Iterable[Any], ddof: int = 1) -> float:
    """Square root of ``variance`` with the same ``ddof`` convention."""
    return _math.sqrt(variance(values, ddof))


def quantile(values: Iterable[Any], q: float) -> float:
    """Linear-interpolation quantile (``h = (n-1)q``), monotone in ``q`` for ``0 <= q <= 1``."""
    q = _num(q, "q")
    if not 0.0 <= q <= 1.0:
        raise MathError("BAD_VALUE", f"quantile needs 0 <= q <= 1, got q={q!r}")
    items = sorted(_num(v, "value") for v in _seq(values))
    if not items:
        raise MathError("EMPTY", "quantile needs at least one value")
    h = (len(items) - 1) * q
    lo = int(_math.floor(h))
    hi = min(lo + 1, len(items) - 1)
    return items[lo] + (h - lo) * (items[hi] - items[lo])


def mode(values: Iterable[Any]) -> float:
    """Most frequent value; ties resolve to the smallest value, so the result is deterministic."""
    items = sorted(_num(v, "value") for v in _seq(values))
    if not items:
        raise MathError("EMPTY", "mode needs at least one value")
    best, best_count, current, count = items[0], 0, items[0], 0
    for v in items:
        count = count + 1 if v == current else 1
        current = v
        if count > best_count:
            best, best_count = v, count
    return best


# ---------------------------------------------------------------- comparators & rounding
def is_close(a: float, b: float, rel_tol: float = 1e-9, abs_tol: float = 0.0) -> bool:
    """``|a - b| <= max(rel_tol * max(|a|, |b|), abs_tol)``; negative tolerances are refused."""
    a, b = _num(a, "a"), _num(b, "b")
    rel_tol, abs_tol = _num(rel_tol, "rel_tol"), _num(abs_tol, "abs_tol")
    if rel_tol < 0.0 or abs_tol < 0.0:
        raise MathError("BAD_VALUE", "is_close tolerances must be non-negative")
    return abs(a - b) <= max(rel_tol * max(abs(a), abs(b)), abs_tol)


def round_half_even(value: float) -> int:
    """Round to the nearest integer, ties to the even neighbour (banker's rounding)."""
    value = _num(value, "value")
    return int(round(value)) if _math.isfinite(value) else (_raise_inf(value))


def _raise_inf(value: float):
    raise MathError("BAD_VALUE", f"cannot round a non-finite value ({value!r})")


def _digits(value: Any, digits: Any) -> tuple:
    value = _num(value, "value")
    digits = _int(digits, "digits")
    if not 0 <= digits <= 15:
        raise MathError("BAD_VALUE", f"digits must be within 0..15, got {digits}")
    return value, digits


def _quantize(value: float, digits: int, mode: str) -> float:
    """Round the *exact* double to ``digits`` places with the given IEEE rounding mode."""
    value, digits = _digits(value, digits)
    with localcontext() as ctx:
        ctx.prec = 60              # well above the 17 significant digits a double carries
        return float(Decimal(value).quantize(Decimal(1).scaleb(-digits), rounding=mode))


def round_to(value: float, digits: int = 0) -> float:
    """Round half-even to ``digits`` decimal places (0..15), e.g. ``round_to(2.5) == 2.0``."""
    return _quantize(value, digits, ROUND_HALF_EVEN)


def floor_to(value: float, digits: int = 0) -> float:
    return _quantize(value, digits, ROUND_FLOOR)


def ceil_to(value: float, digits: int = 0) -> float:
    return _quantize(value, digits, ROUND_CEILING)


def trunc_to(value: float, digits: int = 0) -> float:
    return _quantize(value, digits, ROUND_DOWN)


# ---------------------------------------------------------------- exact integer helpers
def gcd(a: int, b: int) -> int:
    """Non-negative greatest common divisor; ``gcd(0, 0) == 0``."""
    a, b = _int(a, "a"), _int(b, "b")
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a


def lcm(a: int, b: int) -> int:
    """Non-negative least common multiple; any zero operand gives 0."""
    a, b = _int(a, "a"), _int(b, "b")
    if a == 0 or b == 0:
        return 0
    result = abs(a // gcd(a, b) * b)
    if result > I64_MAX:
        raise MathError("OVERFLOW", f"lcm({a}, {b}) does not fit in a signed 64-bit integer")
    return result


def factorial(n: int) -> int:
    """``n!`` for ``0 <= n <= 20`` (21! leaves the signed 64-bit range)."""
    n = _int(n, "n")
    if n < 0:
        raise MathError("BAD_VALUE", f"factorial needs n >= 0, got {n}")
    if n > 20:
        raise MathError("OVERFLOW", f"{n}! does not fit in a signed 64-bit integer")
    return _math.factorial(n)


def binomial(n: int, k: int) -> int:
    """Exact ``C(n, k)``; ``k`` outside ``0..n`` is 0 and ``n > 66`` overflows i64."""
    n, k = _int(n, "n"), _int(k, "k")
    if n < 0:
        raise MathError("BAD_VALUE", f"binomial needs n >= 0, got {n}")
    if k < 0 or k > n:
        return 0
    if n > 66:
        raise MathError("OVERFLOW", f"C({n}, {k}) does not fit in a signed 64-bit integer")
    return _math.comb(n, k)


# ---------------------------------------------------------------- checked conversions
_INT_MODES = {"trunc": _math.trunc, "floor": _math.floor, "ceil": _math.ceil, "round": round}


def to_int(value: Any, mode: str = "trunc", low: Optional[int] = None,
           high: Optional[int] = None) -> int:
    """Convert a number to an int with an explicit ``mode`` and optional bounds.

    NaN, infinity and out-of-range results raise instead of being coerced: a silent wrap is
    how numerical bugs become security bugs.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MathError("BAD_TYPE", f"value must be a number, got {type(value).__name__}")
    if mode not in _INT_MODES:
        raise MathError("BAD_VALUE", f"mode must be one of {sorted(_INT_MODES)}, got {mode!r}")
    if isinstance(value, float):
        if not _math.isfinite(value):
            raise MathError("BAD_VALUE", f"cannot convert non-finite {value!r} to an int")
        result = int(_INT_MODES[mode](value))
    else:
        result = int(value)
    if low is not None and result < _bound(low, "low"):
        raise MathError("OVERFLOW", f"{result} is below the lower bound {low}")
    if high is not None and result > _bound(high, "high"):
        raise MathError("OVERFLOW", f"{result} is above the upper bound {high}")
    return result


def to_i64(value: Any, mode: str = "trunc") -> int:
    """Convert to a signed 64-bit integer or raise ``OVERFLOW``/``BAD_VALUE``."""
    return to_int(value, mode, I64_MIN, I64_MAX)


def to_u64(value: Any, mode: str = "trunc") -> int:
    """Convert to an unsigned 64-bit integer (0..2^64-1) or raise."""
    return to_int(value, mode, 0, U64_MAX)


def to_f32(value: Any) -> float:
    """Round to the IEEE-754 single-precision grid; values that become infinity raise."""
    value = _num(value, "value")
    try:
        result = _F32.unpack(_F32.pack(value))[0]
    except OverflowError:
        raise MathError("OVERFLOW", f"{value!r} is outside the single-precision range (max {_F32_MAX!r})") from None
    if _math.isinf(result) and not _math.isinf(value):
        raise MathError("OVERFLOW", f"{value!r} is outside the single-precision range (max {_F32_MAX!r})")
    return result


def to_f64(value: Any) -> float:
    """Convert to a finite double; NaN is ``BAD_VALUE`` and over-wide ints are ``OVERFLOW``."""
    return _num(value, "value")


EXPORTS = {
    "MathError": MathError,
    "deg": deg, "rad": rad, "sin": sin, "cos": cos, "tan": tan, "asin": asin, "acos": acos,
    "atan": atan, "atan2": atan2, "sinh": sinh, "cosh": cosh, "tanh": tanh,
    "sqrt": sqrt, "cbrt": cbrt, "hypot": hypot,
    "exp": exp, "expm1": expm1, "log": log, "log2": log2, "log10": log10, "log1p": log1p,
    "pow": pow, "pow_int": pow_int, "square": square, "is_pow2": is_pow2,
    "clamp": clamp, "clamp01": clamp01, "lerp": lerp, "smoothstep": smoothstep,
    "sign": sign, "signum_zero": signum_zero,
    "min_of": min_of, "max_of": max_of, "argmin": argmin, "argmax": argmax,
    "mean": mean, "fsum": fsum, "product": product, "median": median, "range_of": range_of,
    "variance": variance, "stddev": stddev, "quantile": quantile, "mode": mode,
    "is_close": is_close, "round_half_even": round_half_even, "round_to": round_to,
    "floor_to": floor_to, "ceil_to": ceil_to, "trunc_to": trunc_to,
    "gcd": gcd, "lcm": lcm, "factorial": factorial, "binomial": binomial,
    "to_int": to_int, "to_i64": to_i64, "to_u64": to_u64, "to_f32": to_f32, "to_f64": to_f64,
}


def main(argv: Optional[list] = None) -> int:
    print(f"clamp(1.5, 0, 1) = {clamp(1.5, 0.0, 1.0)}; lerp(0, 100, 0.25) = {lerp(0.0, 100.0, 0.25)}; "
          f"smoothstep(0, 1, 0.5) = {smoothstep(0.0, 1.0, 0.5)}")
    assert clamp(-2, 0, 1) == 0.0 and lerp(0, 100, 0.25) == 25.0 and smoothstep(0, 1, 0.5) == 0.5

    sample = [2, 4, 4, 4, 5, 5, 7, 9]
    mu, sd, med, q1 = mean(sample), stddev(sample, ddof=0), median(sample), quantile(sample, 0.25)
    print(f"sample={sample}: mean={mu} median={med} pop-stddev={sd:.6f} q1={q1} mode={mode(sample)} range={range_of(sample)}")
    assert mu == 5.0 and med == 4.5 and q1 == 4.0 and mode(sample) == 4.0 and range_of(sample) == 7
    assert abs(sd - 2.0) < 1e-12, sd

    print(f"fsum([0.1]*10) = {fsum([0.1] * 10)!r}; sum([0.1]*10) = {sum([0.1] * 10)!r}")
    assert fsum([0.1] * 10) == 1.0

    print(f"sqrt(2)={sqrt(2):.12f} log2(1024)={log2(1024)} pow(2,10)={pow(2, 10)} cbrt(-27)={cbrt(-27):.6f}")
    assert log2(1024) == 10.0 and pow(2, 10) == 1024.0 and abs(cbrt(-27) + 3.0) < 1e-12

    print(f"gcd(48,18)={gcd(48, 18)} lcm(21,6)={lcm(21, 6)} 12!={factorial(12)} C(10,3)={binomial(10, 3)}")
    assert gcd(48, 18) == 6 and lcm(21, 6) == 42 and factorial(12) == 479001600 and binomial(10, 3) == 120

    print(f"round_half_even(2.5)={round_half_even(2.5)} to_f32(0.1)={to_f32(0.1)!r} to_int(-2.7)={to_int(-2.7)}")
    assert round_half_even(2.5) == 2 and round_half_even(3.5) == 4 and to_int(-2.7) == -2
    assert to_f32(0.1) == 0.10000000149011612 and checked(to_f32)(1e40) is None

    for bad, code in ((lambda: sqrt(-1), "DOMAIN"), (lambda: log(0), "DIVIDE_BY_ZERO"),
                      (lambda: clamp(1, 5, 0), "BAD_VALUE"), (lambda: median([]), "EMPTY"),
                      (lambda: to_u64(-1), "OVERFLOW"), (lambda: variance([1], ddof=1), "BAD_VALUE")):
        try:
            bad()
        except MathError as exc:
            assert exc.code == code, (exc.code, code)
        else:
            raise AssertionError(f"expected {code}")
    print(f"{PASS_TOKEN}: trig/exp/log/pow, clamp/min/max, stable stats, exact integer helpers, checked conversions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
