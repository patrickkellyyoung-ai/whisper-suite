"""Standalone one-pass AI evaluation with explicit scoring and failure evidence.

eval(dataset, scorer) calls scorer(row); with predictor it calls
predictor(row["input"]) then scorer(output, row["expected"]). Scores are finite
0..1 scalars or consistent named metrics. Means include successful cases only;
declared errors remain separate failed records. Unexpected errors propagate.
"""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time

from whisper_lang.stdlib.jsonl_lib import iter_records, write_records

__all__ = ["EvalError", "CaseResult", "EvalReport", "evaluate", "eval", "evaluate_jsonl", "write_report"]


class EvalError(ValueError):
    pass


@dataclass(frozen=True)
class CaseResult:
    index: int
    input: object
    expected: object
    output: object
    scores: dict[str, float]
    elapsed_s: float
    error: dict[str, str] | None = None


@dataclass(frozen=True)
class EvalReport:
    cases: tuple[CaseResult, ...]
    successful: int
    failed: int
    mean_scores: dict[str, float]

    def to_dict(self):
        return asdict(self)


def _scores(value):
    values = value if isinstance(value, Mapping) else {"score": value}
    if not values:
        raise EvalError("scorer must produce at least one metric")
    scores = {}
    for name, score in values.items():
        if not isinstance(name, str) or not name:
            raise EvalError("metric names must be nonempty strings")
        if (isinstance(score, bool) or not isinstance(score, (int, float))
                or not 0 <= score <= 1 or not math.isfinite(score)):
            raise EvalError(f"metric {name!r} must be a finite number from 0 to 1")
        scores[name] = float(score)
    return scores


def _elapsed(start, end):
    if (isinstance(start, bool) or isinstance(end, bool)
            or not isinstance(start, (int, float)) or not isinstance(end, (int, float))
            or not math.isfinite(start) or not math.isfinite(end) or end < start):
        raise EvalError("evaluation clock must be finite and monotonic")
    elapsed = end - start
    if not math.isfinite(elapsed):
        raise EvalError("evaluation duration is outside the finite range")
    return elapsed


def evaluate(dataset, scorer, *, predictor=None, error_types=(), max_cases=10000, clock=time.monotonic) -> EvalReport:
    if not callable(scorer) or (predictor is not None and not callable(predictor)) or not callable(clock):
        raise EvalError("scorer, optional predictor and clock must be callable")
    if isinstance(max_cases, bool) or not isinstance(max_cases, int) or max_cases < 1:
        raise EvalError("max_cases must be a positive integer")
    if not isinstance(error_types, tuple) or any(
        not isinstance(kind, type) or not issubclass(kind, Exception) or kind in (Exception, BaseException)
        for kind in error_types
    ):
        raise EvalError("error_types must be a tuple of explicitly classified exception types")
    if isinstance(dataset, (str, bytes, Mapping)):
        raise EvalError("dataset must be an iterable of cases, not text or a mapping")
    records = []
    metric_names = None
    for index, row in enumerate(dataset):
        if index >= max_cases:
            raise EvalError(f"dataset exceeds max_cases={max_cases}")
        if predictor is not None:
            if not isinstance(row, Mapping) or "input" not in row or "expected" not in row:
                raise EvalError(f"case {index} requires input and expected fields")
            data, expected = row["input"], row["expected"]
        else:
            data, expected = row, None
        start = clock()
        output = None
        error = None
        scores = {}
        try:
            if predictor is None:
                scores = _scores(scorer(row))
            else:
                output = predictor(data)
                scores = _scores(scorer(output, expected))
        except error_types as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}
        elapsed = _elapsed(start, clock())
        if error is None:
            if metric_names is None:
                metric_names = set(scores)
            elif set(scores) != metric_names:
                raise EvalError("all successful cases must produce the same metric names")
        records.append(CaseResult(index, data, expected, output, scores, elapsed, error))
    if not records:
        raise EvalError("dataset must contain at least one case")
    successful = [record for record in records if record.error is None]
    means = {name: math.fsum(record.scores[name] for record in successful) / len(successful)
             for name in sorted(metric_names or ())}
    return EvalReport(tuple(records), len(successful), len(records) - len(successful), means)


eval = evaluate


def evaluate_jsonl(path, scorer, **options):
    records = iter_records(path)
    try:
        return evaluate(records, scorer, **options)
    finally:
        records.close()


def write_report(path, report: EvalReport):
    """Atomically write a summary followed by every actual case as JSONL."""
    if not isinstance(report, EvalReport):
        raise TypeError("report must be EvalReport")
    summary = {"type": "summary", "successful": report.successful, "failed": report.failed,
               "mean_scores": report.mean_scores}
    records = ({"type": "case", **asdict(case)} for case in report.cases)
    from itertools import chain
    return write_records(path, chain([summary], records))


EXPORTS = {name: globals()[name] for name in __all__}


def main():
    import pytest
    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v03" / "test_whisp_364_eval_harness.py"), "-q"])
    if result == 0:
        print("WHISP364_EVAL_HARNESS_OK")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
