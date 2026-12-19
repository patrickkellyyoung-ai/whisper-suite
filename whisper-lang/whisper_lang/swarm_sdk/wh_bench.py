"""``wh bench`` — benchmark harness with statistical outlier rejection (WHISP2-098).

Whisper Lang v2.0 Pillar 3: swarm tooling. Measures Python callables or native
``.wh`` programs with warmup runs, fixed iteration counts and robust statistics:

  * ``outlier_rejection(samples, method="iqr"|"mad"|"none", k=...)`` — Tukey IQR
    fences (default k=1.5) or modified z-score MAD (default k=3.5), returning
    kept/rejected samples and the fences used,
  * ``percentile(samples, pct)`` — linear-interpolation quantiles,
  * ``summarize(samples)`` — mean, median, sample std, min/max, p5/p95 and
    rejection counts,
  * ``benchmark(fn, warmup, iterations, method, k, clock)`` — times a callable
    with injectable clock for deterministic tests,
  * ``bench_wh(source / file)`` — benchmarks a native Whisper program on the VM,
  * ``compare_benchmarks(current, baseline, max_regression=0.10)`` — regression
    gate (+10% slower => status "regression"),
  * ``format_table(results)`` and a CLI:

      wh bench file.wh [--warmup 1] [--iterations 5] [--method iqr]
                       [--json] [--out FILE] [--baseline FILE]
                       [--max-regression 0.10]

Exit codes: 0 ok, 1 performance regression, 2 usage/read/execution error.
Running with no arguments runs the bundled unittest suite (WHISP2_098_OK).
"""

from __future__ import annotations

import argparse
import json
import math
import numbers
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

_ROOT = Path(__file__).resolve().parents[2]   # .../whisper_lang
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

PASS_TOKEN = "WHISP2_098_OK"
_METHODS = ("iqr", "mad", "none")
_DEFAULT_K = {"iqr": 1.5, "mad": 3.5, "none": None}


class BenchError(ValueError):
    """Raised for invalid benchmark inputs, samples or comparisons."""


def _is_real(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _clean_samples(samples: Sequence[Any]) -> list[float]:
    if isinstance(samples, (str, bytes)) or not hasattr(samples, "__iter__"):
        raise BenchError("samples must be a sequence of finite numbers")
    vals: list[float] = []
    for s in samples:
        if not _is_real(s):
            raise BenchError(f"sample must be a real number, got {type(s).__name__}")
        v = float(s)
        if not math.isfinite(v):
            raise BenchError("samples must be finite")
        vals.append(v)
    if not vals:
        raise BenchError("samples must be non-empty")
    return vals


def _validate_k(k: Any) -> float:
    if not _is_real(k):
        raise BenchError("k must be a real number")
    kv = float(k)
    if not math.isfinite(kv) or kv <= 0:
        raise BenchError("k must be a positive finite number")
    return kv


def _quantile(sorted_vals: Sequence[float], p: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    h = (n - 1) * p
    lo = math.floor(h)
    hi = math.ceil(h)
    frac = h - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def percentile(samples: Sequence[Any], pct: float) -> float:
    """Linear-interpolation percentile; ``pct`` in [0, 100]."""
    vals = _clean_samples(samples)
    if not _is_real(pct) or not math.isfinite(float(pct)) or not 0.0 <= float(pct) <= 100.0:
        raise BenchError("pct must be within [0, 100]")
    return _quantile(sorted(vals), float(pct) / 100.0)


@dataclass
class RejectionResult:
    kept: list[float]
    rejected: list[float]
    lower_fence: Optional[float]
    upper_fence: Optional[float]
    method: str
    k: Optional[float]

    @property
    def n_kept(self) -> int:
        return len(self.kept)

    @property
    def n_rejected(self) -> int:
        return len(self.rejected)

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "k": self.k,
            "lower_fence": self.lower_fence,
            "upper_fence": self.upper_fence,
            "n_kept": self.n_kept,
            "n_rejected": self.n_rejected,
            "kept": list(self.kept),
            "rejected": list(self.rejected),
        }


def outlier_rejection(samples: Sequence[Any], method: str = "iqr",
                      k: Optional[float] = None) -> RejectionResult:
    """Reject outliers with Tukey IQR fences or modified z-score MAD."""
    vals = _clean_samples(samples)
    if method not in _METHODS:
        raise BenchError(f"unknown outlier method {method!r}; expected one of {_METHODS}")
    if method == "none":
        if k is not None:
            _validate_k(k)
        return RejectionResult(list(vals), [], None, None, "none", None)
    kv = _DEFAULT_K[method] if k is None else _validate_k(k)

    ordered = sorted(vals)
    if method == "iqr":
        q1 = _quantile(ordered, 0.25)
        q3 = _quantile(ordered, 0.75)
        iqr = q3 - q1
        lo = q1 - kv * iqr
        hi = q3 + kv * iqr
        kept = [v for v in vals if lo <= v <= hi]
        rejected = [v for v in vals if not (lo <= v <= hi)]
        return RejectionResult(kept, rejected, lo, hi, "iqr", kv)

    median = _quantile(ordered, 0.5)
    deviations = sorted(abs(v - median) for v in vals)
    mad = _quantile(deviations, 0.5)
    if mad == 0.0:
        kept = [v for v in vals if v == median]
        rejected = [v for v in vals if v != median]
        return RejectionResult(kept, rejected, median, median, "mad", kv)
    bound = (kv / 0.6745) * mad
    lo = median - bound
    hi = median + bound
    kept = []
    rejected = []
    for v in vals:
        if 0.6745 * abs(v - median) / mad <= kv:
            kept.append(v)
        else:
            rejected.append(v)
    return RejectionResult(kept, rejected, lo, hi, "mad", kv)


@dataclass
class BenchStats:
    iterations: int
    n_kept: int
    n_rejected: int
    mean: float
    median: float
    std: float
    min: float
    max: float
    p5: float
    p95: float
    unit: str
    method: str
    k: Optional[float]
    rejected_values: list[float] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "iterations": self.iterations,
            "n_kept": self.n_kept,
            "n_rejected": self.n_rejected,
            "mean": self.mean,
            "median": self.median,
            "std": self.std,
            "min": self.min,
            "max": self.max,
            "p5": self.p5,
            "p95": self.p95,
            "unit": self.unit,
            "method": self.method,
            "k": self.k,
            "rejected": list(self.rejected_values),
        }


def summarize(samples: Sequence[Any], *, method: str = "iqr", k: Optional[float] = None,
              unit: str = "s") -> BenchStats:
    """Robust summary statistics after outlier rejection."""
    raw = _clean_samples(samples)
    rej = outlier_rejection(raw, method=method, k=k)
    kept = sorted(rej.kept)
    n = len(kept)
    mean = sum(kept) / n
    if n > 1:
        var = sum((x - mean) ** 2 for x in kept) / (n - 1)
        std = math.sqrt(var)
    else:
        std = 0.0
    return BenchStats(
        iterations=len(raw),
        n_kept=n,
        n_rejected=len(rej.rejected),
        mean=mean,
        median=_quantile(kept, 0.5),
        std=std,
        min=kept[0],
        max=kept[-1],
        p5=_quantile(kept, 0.05),
        p95=_quantile(kept, 0.95),
        unit=unit,
        method=rej.method,
        k=rej.k,
        rejected_values=list(rej.rejected),
    )


@dataclass
class BenchResult:
    name: str
    warmup: int
    iterations: int
    method: str
    unit: str
    stats: BenchStats
    samples: list[float]
    total_duration_s: float

    @property
    def median(self) -> float:
        return self.stats.median

    @property
    def mean(self) -> float:
        return self.stats.mean

    @property
    def std(self) -> float:
        return self.stats.std

    @property
    def min(self) -> float:
        return self.stats.min

    @property
    def max(self) -> float:
        return self.stats.max

    @property
    def p5(self) -> float:
        return self.stats.p5

    @property
    def p95(self) -> float:
        return self.stats.p95

    @property
    def n_kept(self) -> int:
        return self.stats.n_kept

    @property
    def n_rejected(self) -> int:
        return self.stats.n_rejected

    def as_dict(self) -> dict[str, Any]:
        out = {
            "name": self.name,
            "warmup": self.warmup,
            "method": self.method,
            "unit": self.unit,
            "samples": list(self.samples),
            "total_duration_s": self.total_duration_s,
        }
        out.update(self.stats.as_dict())
        return out


def benchmark(fn: Callable[[], Any], *, name: Optional[str] = None,
              warmup: int = 3, iterations: int = 30,
              method: str = "iqr", k: Optional[float] = None,
              clock: Optional[Callable[[], float]] = None,
              unit: str = "s") -> BenchResult:
    """Time ``fn`` over ``iterations`` runs after ``warmup`` untimed runs."""
    if not callable(fn):
        raise BenchError("fn must be callable")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise BenchError("warmup must be a non-negative integer")
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
        raise BenchError("iterations must be a positive integer")
    if method not in _METHODS:
        raise BenchError(f"unknown outlier method {method!r}; expected one of {_METHODS}")
    if k is not None:
        _validate_k(k)
    clk = clock if clock is not None else time.perf_counter

    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(iterations):
        t0 = clk()
        fn()
        t1 = clk()
        if not (_is_real(t0) and _is_real(t1)):
            raise BenchError("clock must return real numbers")
        d = float(t1) - float(t0)
        if not math.isfinite(d) or d < 0:
            raise BenchError("clock produced a negative or non-finite duration")
        samples.append(d)

    stats = summarize(samples, method=method, k=k, unit=unit)
    bench_name = name if name is not None else getattr(fn, "__name__", "benchmark")
    return BenchResult(
        name=str(bench_name),
        warmup=warmup,
        iterations=iterations,
        method=method,
        unit=unit,
        stats=stats,
        samples=samples,
        total_duration_s=sum(samples),
    )


# ---- native .wh benchmarking ---------------------------------------------------

def bench_wh(source: str, *, name: Optional[str] = None,
             warmup: int = 2, iterations: int = 10,
             method: str = "iqr", k: Optional[float] = None,
             token: Optional[str] = None) -> BenchResult:
    """Benchmark executing a native ``.wh`` program on the Whisper VM."""
    if not isinstance(source, str) or not source.strip():
        raise BenchError("wh source must be a non-empty string")
    from whisper_lang.vm.full_runtime import run_whisper_program  # noqa: PLC0415

    def run_once() -> None:
        try:
            ret, printed, _env = run_whisper_program(
                source, call_main=True, capture_stdout=True)
        except Exception as exc:  # noqa: BLE001
            raise BenchError(f"wh benchmark program failed: {type(exc).__name__}: {exc}") from exc
        out = "\n".join(str(line) for line in printed)
        if token is not None and token not in out and not (
                isinstance(ret, str) and token in ret):
            raise BenchError(f"wh benchmark token {token!r} not found in output")
        if ret is False:
            raise BenchError("wh benchmark program returned false")

    default_name = "wh-program"
    if name is None:
        import hashlib  # noqa: PLC0415
        default_name = "wh:" + hashlib.sha256(source.encode("utf-8")).hexdigest()[:8]
    return benchmark(run_once, name=name or default_name, warmup=warmup,
                     iterations=iterations, method=method, k=k)


def bench_wh_file(path: str | Path, *, warmup: int = 2, iterations: int = 10,
                  method: str = "iqr", k: Optional[float] = None,
                  token: Optional[str] = None) -> BenchResult:
    p = Path(path)
    if not p.is_file():
        raise BenchError(f"wh file not found: {p}")
    try:
        source = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise BenchError(f"cannot read {p}: {exc}") from exc
    return bench_wh(source, name=str(p), warmup=warmup, iterations=iterations,
                    method=method, k=k, token=token)


# ---- comparison & presentation ---------------------------------------------------

@dataclass
class ComparisonReport:
    current_median: float
    baseline_median: float
    ratio: float
    pct_change: float
    max_regression: float
    status: str      # "ok" | "regression" | "improvement"

    @property
    def is_regression(self) -> bool:
        return self.status == "regression"

    @property
    def is_improvement(self) -> bool:
        return self.status == "improvement"

    def as_dict(self) -> dict[str, Any]:
        return {
            "current_median": self.current_median,
            "baseline_median": self.baseline_median,
            "ratio": self.ratio,
            "pct_change": self.pct_change,
            "max_regression": self.max_regression,
            "status": self.status,
            "is_regression": self.is_regression,
        }


def _median_of(value: Any) -> float:
    if isinstance(value, BenchResult):
        m = value.median
    elif isinstance(value, Mapping):
        m = value.get("median")
    else:
        m = value
    if not _is_real(m):
        raise BenchError("median value must be a real number")
    mv = float(m)
    if not math.isfinite(mv) or mv <= 0:
        raise BenchError("median must be a positive finite number")
    return mv


def compare_benchmarks(current: Any, baseline: Any, *,
                       max_regression: float = 0.10) -> ComparisonReport:
    """Compare current vs baseline medians; > max_regression slower = regression."""
    if not _is_real(max_regression) or not math.isfinite(float(max_regression)) \
            or float(max_regression) < 0:
        raise BenchError("max_regression must be a non-negative finite fraction")
    cur = _median_of(current)
    base = _median_of(baseline)
    ratio = cur / base
    pct_change = (ratio - 1.0) * 100.0
    if ratio > 1.0 + float(max_regression):
        status = "regression"
    elif ratio < 1.0 - float(max_regression):
        status = "improvement"
    else:
        status = "ok"
    return ComparisonReport(cur, base, ratio, pct_change,
                            float(max_regression), status)


def format_table(results: Sequence[BenchResult]) -> str:
    """Format benchmark results as a plain-text table."""
    if not results:
        raise BenchError("format_table requires at least one result")
    headers = ["Name", "Kept/Iters", "Median", "Mean", "Std", "Min", "P95", "Rejected"]
    rows = []
    for r in results:
        s = r.stats
        rows.append([
            r.name,
            f"{s.n_kept}/{s.iterations}",
            f"{s.median:.6g}",
            f"{s.mean:.6g}",
            f"{s.std:.6g}",
            f"{s.min:.6g}",
            f"{s.p95:.6g}",
            str(s.n_rejected),
        ])
    widths = [max(len(headers[i]), *(len(row[i]) for row in rows))
              for i in range(len(headers))]
    header_line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    sep_line = "  ".join("-" * widths[i] for i in range(len(headers)))
    body = ["  ".join(row[i].ljust(widths[i]) for i in range(len(headers)))
            for row in rows]
    return "\n".join([header_line, sep_line, *body])


# ---- CLI ------------------------------------------------------------------------

def _run_self_tests() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[2] / "tests"
    suite = unittest.defaultTestLoader.discover(
        str(tests), pattern="test_whisp2_098_wh_bench.py")
    if suite.countTestCases() == 0:
        print("no wh bench tests discovered", file=sys.stderr)
        return 1
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    print(PASS_TOKEN + ": wh bench harness with outlier rejection verified")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        return _run_self_tests()
    parser = argparse.ArgumentParser(
        prog="wh bench",
        description="Benchmark .wh programs with statistical outlier rejection")
    parser.add_argument("files", nargs="*", help=".wh files to benchmark")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--method", choices=_METHODS, default="iqr")
    parser.add_argument("--k", type=float, default=None)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--out", default=None)
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--max-regression", type=float, default=0.10)
    args = parser.parse_args(args_list)
    if not args.files:
        return _run_self_tests()

    results: list[BenchResult] = []
    for f in args.files:
        try:
            res = bench_wh_file(f, warmup=args.warmup, iterations=args.iterations,
                                method=args.method, k=args.k)
        except BenchError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        results.append(res)

    payload: dict[str, Any] = {
        "warmup": args.warmup,
        "iterations": args.iterations,
        "method": args.method,
        "results": [r.as_dict() for r in results],
        "total_duration_s": sum(r.total_duration_s for r in results),
    }

    comparisons: list[dict[str, Any]] = []
    any_regression = False
    if args.baseline:
        try:
            baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"error: cannot read baseline {args.baseline}: {exc}", file=sys.stderr)
            return 2
        if isinstance(baseline, Mapping) and isinstance(baseline.get("results"), list) \
                and baseline["results"]:
            base_medians = [r.get("median") if isinstance(r, Mapping) else r
                            for r in baseline["results"]]
        elif isinstance(baseline, Mapping) and "median" in baseline:
            base_medians = [baseline["median"]]
        else:
            print("error: baseline file has no results/median", file=sys.stderr)
            return 2
        for i, res in enumerate(results):
            base_val = base_medians[min(i, len(base_medians) - 1)]
            try:
                comp = compare_benchmarks(res, base_val,
                                          max_regression=args.max_regression)
            except BenchError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            entry = comp.as_dict()
            entry["name"] = res.name
            comparisons.append(entry)
            any_regression = any_regression or comp.is_regression
        payload["comparisons"] = comparisons
        payload["regression"] = any_regression

    if args.out:
        try:
            Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write {args.out}: {exc}", file=sys.stderr)
            return 2

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(format_table(results))
        for entry in comparisons:
            print(f"{entry['status']}: {entry['name']} "
                  f"{entry['pct_change']:+.2f}% vs baseline "
                  f"({entry['current_median']:.6g}s vs {entry['baseline_median']:.6g}s)")
    return 1 if any_regression else 0


if __name__ == "__main__":
    raise SystemExit(main())
