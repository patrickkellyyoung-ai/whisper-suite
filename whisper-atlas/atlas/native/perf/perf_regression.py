"""ATLAS native tokens/second regression gate with JSON baseline support."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class RegressionResult:
    baseline_tokens_per_second: float
    current_tokens_per_second: float
    drop_fraction: float
    allowed_drop_fraction: float
    passed: bool


def median_throughput(samples: Sequence[float]) -> float:
    if not samples:
        raise ValueError("at least one throughput sample is required")
    values = [float(v) for v in samples]
    if any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("throughput samples must be finite and positive")
    return statistics.median(values)


def evaluate_regression(baseline_samples: Sequence[float],
                        current_samples: Sequence[float],
                        max_drop_fraction: float = 0.10) -> RegressionResult:
    """Compare median throughputs; equality at the threshold still passes."""
    if not math.isfinite(max_drop_fraction) or not 0 <= max_drop_fraction < 1:
        raise ValueError("max_drop_fraction must be finite and in [0, 1)")
    baseline = median_throughput(baseline_samples)
    current = median_throughput(current_samples)
    drop = max(0.0, (baseline - current) / baseline)
    return RegressionResult(baseline, current, drop, max_drop_fraction,
                            drop <= max_drop_fraction + 1e-12)


def load_samples(path: str | Path, key: str = "tokens_per_second") -> list[float]:
    """Load either a numeric JSON list or a benchmark object with sample list."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = data if isinstance(data, list) else data.get(key) if isinstance(data, dict) else None
    if not isinstance(raw, list):
        raise ValueError(f"{path}: expected JSON list or object field {key!r}")
    return [float(v) for v in raw]


def _self_test() -> None:
    passing = evaluate_regression([100, 102, 98], [90, 91, 89])
    assert passing.passed and abs(passing.drop_fraction - 0.10) < 1e-12, passing
    failing = evaluate_regression([100, 100], [89, 88])
    assert not failing.passed and failing.drop_fraction > 0.10, failing
    recovering = evaluate_regression([100], [125])
    assert recovering.passed and recovering.drop_fraction == 0.0, recovering
    for values in ([], [0], [-1], [float("nan")], [float("inf")]):
        try:
            median_throughput(values)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid throughput accepted: {values}")
    for threshold in (-0.1, 1, float("nan")):
        try:
            evaluate_regression([1], [1], threshold)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid threshold accepted: {threshold}")
    print("PERF_REGRESSION_PASS", json.dumps({"threshold": asdict(passing),
                                              "failure": asdict(failing)}, sort_keys=True))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", help="JSON baseline samples file")
    parser.add_argument("--current", help="JSON current samples file")
    parser.add_argument("--max-drop", type=float, default=0.10)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--token", default="PERF_REGRESSION_PASS")
    args = parser.parse_args(argv)
    if args.self_test or (not args.baseline and not args.current):
        _self_test()
        return 0
    if not args.baseline or not args.current:
        parser.error("--baseline and --current are required unless --self-test is used")
    result = evaluate_regression(load_samples(args.baseline), load_samples(args.current), args.max_drop)
    print("PERF_REGRESSION_RESULT", json.dumps(asdict(result), sort_keys=True))
    print(args.token)
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
