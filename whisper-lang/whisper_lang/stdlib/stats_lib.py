"""Whisper stdlib: statistics (WHISP-326) - mean, median, stdev, percentiles, linear regression, Pearson correlation.

Accuracy rules (each is exercised against exact rational arithmetic or an independent library in the tests):

* Sums use ``math.fsum`` (exactly rounded) and variances use a compensated two-pass algorithm, so data such as
  ``1e9 + small`` (where the textbook sum-of-squares formula loses every digit) is handled correctly.
* Integer-only data is summed exactly; ``mean`` of huge ints is correctly rounded, not truncated through a float.
* Input is validated up front: numbers only (no ``bool``), finite only.  ``NaN``/``inf`` raise ``StatsError("BAD_VALUE")``
  instead of silently poisoning every later result.
* Undefined results raise, they do not return ``NaN``: stdev of one sample (``NOT_ENOUGH_DATA``), correlation or a
  regression slope with zero variance in ``x`` (``ZERO_VARIANCE``).

Return types: ``mean``/``variance``/``stdev``/``median``/``percentile``/regression/correlation are always ``float``;
``minimum``/``maximum``/``mode`` return the element as given.  Whisper VM ``Int``/``Float``/``List`` values are accepted
anywhere a number / sequence is.

Percentile methods (``percentile(data, p, method=...)``, ``p`` in 0..100): ``linear`` (default; NumPy's default and
Excel's PERCENTILE.INC: position ``(n-1)p/100``), ``lower``, ``higher``, ``nearest`` (round half to even position),
``midpoint``, and ``nearest_rank`` (the classic "smallest value with at least p% of the data at or below it").
"""
from __future__ import annotations

import os as _os
import sys as _sys

if __name__ == "__main__":
    # Run as a script, Python puts THIS folder first on sys.path, where stdlib/collections.py would shadow the
    # real ``collections`` module and break every import below.  Drop the script folder; the package import is
    # added back explicitly after the imports.
    _here = _os.path.dirname(_os.path.abspath(__file__))
    _sys.path[:] = [p for p in _sys.path if _os.path.abspath(p or ".") != _here]

import math
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from whisper_lang.vm import values as V  # noqa: E402

__all__ = ["StatsError", "Regression", "RunningStats", "mean", "median", "mode", "multimode", "minimum", "maximum",
           "variance", "stdev", "pvariance", "pstdev", "percentile", "p50", "p95", "p99", "quantiles", "covariance",
           "pearson", "linear_regression", "zscores", "summary", "EXPORTS", "METHODS"]

PASS_TOKEN = "WHISP-326 PASS"
METHODS = ("linear", "lower", "higher", "nearest", "midpoint", "nearest_rank")


class StatsError(ValueError):
    """Misuse or undefined result.  ``code``: EMPTY, BAD_TYPE, BAD_VALUE, NOT_ENOUGH_DATA, ZERO_VARIANCE, LENGTH_MISMATCH,
    BAD_PERCENT, BAD_METHOD."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code, self.detail = code, message


def _num(x: Any, where: str = "value") -> Any:
    if isinstance(x, (V.Int, V.Float)):
        x = x.n
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise StatsError("BAD_TYPE", f"{where} must be a number, got {type(x).__name__}")
    if isinstance(x, float) and not math.isfinite(x):
        raise StatsError("BAD_VALUE", f"{where} must be finite, got {x!r}")
    return x


def _data(data: Any, name: str = "data", minimum: int = 1) -> list:
    if isinstance(data, V.List):
        data = data.items
    if isinstance(data, (str, bytes, dict)) or not hasattr(data, "__iter__"):
        raise StatsError("BAD_TYPE", f"{name} must be a sequence of numbers, got {type(data).__name__}")
    out = [_num(x, f"{name}[{i}]") for i, x in enumerate(data)]
    if len(out) < minimum:
        if not out:
            raise StatsError("EMPTY", f"{name} is empty")
        raise StatsError("NOT_ENOUGH_DATA", f"{name} needs at least {minimum} values, got {len(out)}")
    return out


def _fsum(xs: Sequence[Any]) -> float:
    return math.fsum(xs)


def _exact_sum(xs: Sequence[Any]) -> Any:
    """Exact when every element is an int (returns int), otherwise the correctly rounded float sum."""
    return sum(xs) if all(isinstance(x, int) for x in xs) else _fsum(xs)


def _div(a: Any, n: int) -> float:
    return a / n  # int / int is correctly rounded by Python; float / int is a single rounding


def mean(data: Any) -> float:
    xs = _data(data)
    try:
        return _div(_exact_sum(xs), len(xs))
    except OverflowError:
        try:
            return float(sum(Fraction(x) for x in xs) / len(xs))
        except OverflowError as exc:
            raise StatsError("BAD_VALUE", "mean is outside the finite float range") from exc


def _ss(xs: list, m: float) -> float:
    """Compensated two-pass sum of squared deviations from ``m``."""
    devs = [x - m for x in xs]
    return _fsum([d * d for d in devs]) - _fsum(devs) ** 2 / len(xs)


def _var(xs: list, ddof: int) -> float:
    n = len(xs)
    if n - ddof < 1:
        raise StatsError("NOT_ENOUGH_DATA", f"need at least {ddof + 1} values for this variance, got {n}")
    if all(isinstance(x, int) for x in xs) and n <= 50_000:
        # exact rational arithmetic for integer data: no cancellation at all
        s, s2 = sum(xs), sum(x * x for x in xs)
        return float(Fraction(s2 * n - s * s, n * (n - ddof)))
    return max(0.0, _ss(xs, mean(xs)) / (n - ddof))


def variance(data: Any, sample: bool = True) -> float:
    return _var(_data(data), 1 if sample else 0)


def pvariance(data: Any) -> float:
    return _var(_data(data), 0)


def stdev(data: Any, sample: bool = True) -> float:
    return math.sqrt(_var(_data(data), 1 if sample else 0))


def pstdev(data: Any) -> float:
    return math.sqrt(_var(_data(data), 0))


def minimum(data: Any) -> Any:
    return min(_data(data))


def maximum(data: Any) -> Any:
    return max(_data(data))


def median(data: Any) -> float:
    xs = sorted(_data(data))
    n, mid = len(xs), len(xs) // 2
    if n % 2:
        return float(xs[mid]) if not isinstance(xs[mid], int) else xs[mid] / 1
    a, b = xs[mid - 1], xs[mid]
    if isinstance(a, int) and isinstance(b, int):
        return (a + b) / 2
    try:
        return _fsum([a, b]) / 2
    except OverflowError:
        return a * 0.5 + b * 0.5


def multimode(data: Any) -> list:
    xs = _data(data)
    counts: dict = {}
    for x in xs:
        counts[x] = counts.get(x, 0) + 1          # 1 == 1.0 share a slot, like Python equality
    top = max(counts.values())
    return sorted(k for k, c in counts.items() if c == top)


def mode(data: Any) -> Any:
    """The most common value; ties go to the smallest."""
    return multimode(data)[0]


def _check_p(p: Any) -> float:
    if isinstance(p, (V.Int, V.Float)):
        p = p.n
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 100:
        raise StatsError("BAD_PERCENT", f"percentile must be a number between 0 and 100, got {p!r}")
    return p


def _percentile_sorted(xs: list, p: Any, method: str) -> float:
    n = len(xs)
    pf = Fraction(p)
    if method == "nearest_rank":
        rank = max(1, math.ceil(pf * n / 100))
        return float(xs[rank - 1])
    pos = (n - 1) * pf / 100                       # exact rational position
    lo = math.floor(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    if method == "lower":
        return float(xs[lo])
    if method == "higher":
        return float(xs[math.ceil(pos)])
    if method == "nearest":
        return float(xs[round(pos)])               # round half to even, like NumPy
    if method == "midpoint":
        return float((Fraction(xs[lo]) + Fraction(xs[math.ceil(pos)])) / 2)
    if frac == 0:
        return float(xs[lo])
    a, b = Fraction(xs[lo]), Fraction(xs[hi])
    return float(a + (b - a) * frac)               # exact interpolation, rounded once


def percentile(data: Any, p: Any, method: str = "linear") -> float:
    if method not in METHODS:
        raise StatsError("BAD_METHOD", f"method must be one of {', '.join(METHODS)}, got {method!r}")
    p = _check_p(p)
    return _percentile_sorted(sorted(_data(data)), p, method)


def p50(data: Any) -> float:
    return percentile(data, 50)


def p95(data: Any) -> float:
    return percentile(data, 95)


def p99(data: Any) -> float:
    return percentile(data, 99)


def quantiles(data: Any, n: int = 4, method: str = "linear") -> list:
    """The ``n - 1`` cut points dividing the data into ``n`` equal-probability groups (quartiles by default)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise StatsError("BAD_VALUE", f"n must be an integer >= 2, got {n!r}")
    if method not in METHODS:
        raise StatsError("BAD_METHOD", f"method must be one of {', '.join(METHODS)}, got {method!r}")
    xs = sorted(_data(data))
    return [_percentile_sorted(xs, Fraction(100 * i, n), method) for i in range(1, n)]


def _pair(x: Any, y: Any, minimum_n: int = 2) -> tuple:
    xs, ys = _data(x, "x", minimum_n), _data(y, "y", minimum_n)
    if len(xs) != len(ys):
        raise StatsError("LENGTH_MISMATCH", f"x has {len(xs)} values but y has {len(ys)}")
    return xs, ys


def _centered(xs: list) -> tuple:
    m = mean(xs)
    return m, [x - m for x in xs]


def covariance(x: Any, y: Any, sample: bool = True) -> float:
    xs, ys = _pair(x, y, 2 if sample else 1)
    _, dx = _centered(xs)
    _, dy = _centered(ys)
    n = len(xs)
    return (_fsum([a * b for a, b in zip(dx, dy)]) - _fsum(dx) * _fsum(dy) / n) / (n - (1 if sample else 0))


def pearson(x: Any, y: Any) -> float:
    xs, ys = _pair(x, y)
    mx, dx = _centered(xs)
    my, dy = _centered(ys)
    sxx = _fsum([a * a for a in dx]) - _fsum(dx) ** 2 / len(xs)
    syy = _fsum([b * b for b in dy]) - _fsum(dy) ** 2 / len(xs)
    if sxx <= 0 or syy <= 0:
        raise StatsError("ZERO_VARIANCE", "correlation is undefined when x or y is constant")
    sxy = _fsum([a * b for a, b in zip(dx, dy)]) - _fsum(dx) * _fsum(dy) / len(xs)
    return max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))


@dataclass(frozen=True)
class Regression:
    slope: float
    intercept: float
    r2: float
    n: int

    def predict(self, x: Any) -> float:
        return self.slope * _num(x, "x") + self.intercept

    def to_dict(self) -> dict:
        return {"slope": self.slope, "intercept": self.intercept, "r2": self.r2, "n": self.n}


def linear_regression(x: Any, y: Any) -> Regression:
    """Ordinary least squares ``y = slope * x + intercept``; ``r2`` is 1 - SSres/SStot (1.0 when y is constant and fit)."""
    xs, ys = _pair(x, y)
    n = len(xs)
    mx, dx = _centered(xs)
    my, dy = _centered(ys)
    sxx = _fsum([a * a for a in dx]) - _fsum(dx) ** 2 / n
    if sxx <= 0:
        raise StatsError("ZERO_VARIANCE", "regression is undefined when every x is the same")
    sxy = _fsum([a * b for a, b in zip(dx, dy)]) - _fsum(dx) * _fsum(dy) / n
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_res = _fsum([(b - slope * a) ** 2 for a, b in zip(dx, dy)])
    ss_tot = _fsum([b * b for b in dy]) - _fsum(dy) ** 2 / n
    r2 = 1.0 if ss_tot <= 0 and ss_res <= 1e-24 * max(1.0, ss_tot) else (1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0)
    return Regression(slope, intercept, max(0.0, min(1.0, r2)), n)


def zscores(data: Any, sample: bool = True) -> list:
    xs = _data(data, minimum=2 if sample else 1)
    m, sd = mean(xs), stdev(xs, sample)
    if sd == 0:
        raise StatsError("ZERO_VARIANCE", "z-scores are undefined when every value is the same")
    return [(x - m) / sd for x in xs]


def summary(data: Any) -> dict:
    xs = sorted(_data(data))
    return {"count": len(xs), "mean": mean(xs), "median": median(xs), "min": xs[0], "max": xs[-1],
            "stdev": stdev(xs) if len(xs) > 1 else None, "p50": _percentile_sorted(xs, 50, "linear"),
            "p95": _percentile_sorted(xs, 95, "linear"), "p99": _percentile_sorted(xs, 99, "linear")}


class RunningStats:
    """Streaming count/mean/variance/min/max (Welford) that can be merged (Chan et al.) - for data too big to hold."""

    def __init__(self) -> None:
        self.n, self._mean, self._m2 = 0, 0.0, 0.0
        self.min = self.max = None

    def update(self, x: Any) -> "RunningStats":
        x = _num(x)
        self.n += 1
        d = x - self._mean
        self._mean += d / self.n
        self._m2 += d * (x - self._mean)
        self.min = x if self.min is None or x < self.min else self.min
        self.max = x if self.max is None or x > self.max else self.max
        return self

    def extend(self, xs: Iterable[Any]) -> "RunningStats":
        for x in xs:
            self.update(x)
        return self

    def merge(self, other: "RunningStats") -> "RunningStats":
        out = RunningStats()
        out.n = self.n + other.n
        if out.n:
            d = other._mean - self._mean
            out._mean = (self._mean * self.n + other._mean * other.n) / out.n
            out._m2 = self._m2 + other._m2 + d * d * self.n * other.n / out.n
        cands = [v for v in (self.min, other.min) if v is not None]
        out.min = min(cands) if cands else None
        cands = [v for v in (self.max, other.max) if v is not None]
        out.max = max(cands) if cands else None
        return out

    @property
    def mean(self) -> float:
        if not self.n:
            raise StatsError("EMPTY", "no values were added")
        return self._mean

    def variance(self, sample: bool = True) -> float:
        d = self.n - (1 if sample else 0)
        if d < 1:
            raise StatsError("NOT_ENOUGH_DATA", "not enough values for this variance")
        return max(0.0, self._m2 / d)

    def stdev(self, sample: bool = True) -> float:
        return math.sqrt(self.variance(sample))


EXPORTS = {n: globals()[n] for n in ("mean", "median", "mode", "multimode", "minimum", "maximum", "variance", "stdev",
                                      "pvariance", "pstdev", "percentile", "p50", "p95", "p99", "quantiles", "covariance",
                                      "pearson", "linear_regression", "zscores", "summary", "RunningStats")}


def main(argv: Optional[list] = None) -> int:
    data = list(range(1, 101))
    s = summary(data)
    print(f"1..100: mean={s['mean']} median={s['median']} stdev={s['stdev']:.6f} p95={s['p95']} p99={s['p99']}")
    assert s["mean"] == 50.5 and s["p95"] == 95.05 and abs(s["p99"] - 99.01) < 1e-9
    assert abs(pvariance(data) - 833.25) < 1e-9                    # (n^2 - 1) / 12
    ax = [10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5]
    ay = [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]
    r = linear_regression(ax, ay)
    print(f"Anscombe I: y = {r.slope:.4f}x + {r.intercept:.4f}, r2 = {r.r2:.4f}, r = {pearson(ax, ay):.4f}")
    assert abs(r.slope - 0.5001) < 1e-4 and abs(r.intercept - 3.0001) < 1e-4 and abs(pearson(ax, ay) - 0.8164) < 1e-4
    assert abs(variance([1e9 + 4, 1e9 + 7, 1e9 + 13, 1e9 + 16]) - 30.0) < 1e-9     # naive sum-of-squares gives garbage here
    print(f"{PASS_TOKEN}: exact/stable statistics, percentiles, regression and correlation against analytical references")
    print("WHISP326_STATS_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
