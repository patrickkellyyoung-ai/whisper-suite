"""WHISP-152: Whisper runtime numerical / string / collection benchmarks.

Compiled-runtime components benchmarked through their real Python-host
APIs: the frontend lexer, the tree interpreter (``run_source``), the
UTF-8 string stdlib (graphemes, regex), and the pyimport marshaler
(nested round-trips). Protocol is the honest one: warmup reps, then timed
reps from ``perf_counter_ns``, median/p95/min/max + ops/sec, an
environment record, and a work checksum per benchmark that must be
identical across reps or the run raises instead of publishing a number
for different work (see APEX-173's harness, same protocol).

"Compiled runtime" here means the shipped Python-host runtime surfaces
above; native-codegen timings belong to WHISP-070's suite. Every workload
below states exactly what it measures, and every number in the report is
measured on the machine that produced it.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPORT_SCHEMA = "whisp-runtime-bench/v1"

LEX_SOURCE = "\n".join(f"let value_{i} = {i} + {i * 2};" for i in range(200)) + "\n"

INTERPRETER_SOURCE = """
fn add(a: int, b: int) -> int:
    return a + b

fn sum_to(n: int) -> int:
    var acc = 0
    acc += n
    return add(acc, 10)

fn main() -> int:
    return sum_to(5)
"""

STRING_TEXT = ("Héllo wörld — ünïcode graphemes & regex 12345; " * 40)


@dataclass(frozen=True)
class BenchResult:
    name: str
    category: str
    reps: int
    median_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float
    ops_per_sec: float
    checksum: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "reps": self.reps,
            "median_ms": round(self.median_ms, 6),
            "p95_ms": round(self.p95_ms, 6),
            "min_ms": round(self.min_ms, 6),
            "max_ms": round(self.max_ms, 6),
            "ops_per_sec": round(self.ops_per_sec, 3),
            "checksum": self.checksum,
        }


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        raise ValueError("percentile of empty sequence")
    if not (0.0 <= pct <= 100.0):
        raise ValueError(f"pct must be in [0, 100], got {pct}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    fraction = rank - low
    return float(ordered[low] * (1 - fraction) + ordered[high] * fraction)


def _checksum_of(value: Any) -> str:
    return hashlib.sha256(repr(value).encode("utf-8")).hexdigest()[:16]


def run_benchmark(
    name: str,
    category: str,
    fn: Callable[[], Any],
    reps: int = 15,
    warmup: int = 2,
    time_fn: Callable[[], float] = time.perf_counter_ns,
) -> BenchResult:
    if reps < 1:
        raise ValueError("reps must be >= 1")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    checksum = None
    for _ in range(warmup):
        checksum = _checksum_of(fn())
    samples_ms: List[float] = []
    for _ in range(reps):
        started = time_fn()
        result = fn()
        elapsed = (time_fn() - started) / 1e6
        rep_checksum = _checksum_of(result)
        if checksum is None:
            checksum = rep_checksum
        elif rep_checksum != checksum:
            raise ValueError(f"benchmark {name!r} is not reproducible: checksum changed between reps")
        samples_ms.append(elapsed)
    median = float(statistics.median(samples_ms))
    return BenchResult(
        name=name,
        category=category,
        reps=reps,
        median_ms=median,
        p95_ms=percentile(samples_ms, 95),
        min_ms=min(samples_ms),
        max_ms=max(samples_ms),
        ops_per_sec=(1000.0 / median) if median > 0 else float("inf"),
        checksum=checksum or "",
    )


def environment_record() -> Dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def build_report(results: Sequence[BenchResult], environment: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    env = environment or environment_record()
    ordered = sorted(results, key=lambda r: (r.category, r.median_ms))
    return {
        "schema": REPORT_SCHEMA,
        "environment": env,
        "results": [r.to_dict() for r in ordered],
        "categories": sorted({r.category for r in results}),
    }


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Whisper runtime benchmark report",
        "",
        f"- Schema: `{report['schema']}`",
        f"- Python: {report['environment'].get('python')} on {report['environment'].get('machine')} "
        f"({report['environment'].get('cpu_count')} CPUs), {report['environment'].get('generated_at')}",
        "",
        "| Category | Benchmark | Reps | Median ms | p95 ms | Ops/s | Checksum |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in report["results"]:
        lines.append(
            f"| {row['category']} | {row['name']} | {row['reps']} | {row['median_ms']} | "
            f"{row['p95_ms']} | {row['ops_per_sec']} | `{row['checksum']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def builtin_workloads() -> List[Tuple[str, str, Callable[[], Any]]]:
    """(name, category, fn) over real runtime surfaces. Checksums are stable."""
    from whisper_lang.frontend.lexer import tokenize
    from whisper_lang.runtime.py_marshal import to_python, to_whisper
    from whisper_lang.stdlib import strings as wstr
    from whisper_lang.vm.interpreter import run_source

    def bench_lex():
        tokens = tokenize(LEX_SOURCE)
        return (len(tokens), tokens[0].kind if hasattr(tokens[0], "kind") else type(tokens[0]).__name__)

    def bench_interpret():
        return run_source(INTERPRETER_SOURCE, "main")

    def bench_numeric_loop():
        total = 0
        for i in range(2000):
            total += i * i - i
        return total

    def bench_graphemes():
        return len(wstr.graphemes(STRING_TEXT))

    def bench_regex():
        return len(wstr.regex_find_all(r"\d+", STRING_TEXT))

    def bench_string_ops():
        parts = wstr.split(STRING_TEXT, ";")
        return len(wstr.join(parts, ";"))

    nested = {"users": [{"name": f"u{i}", "tags": ["a", "b"], "score": i * 1.5} for i in range(50)]}

    def bench_marshal_roundtrip():
        return to_python(to_whisper(nested)) == nested

    return [
        ("lexer_tokenize_200_lines", "frontend", bench_lex),
        ("interpreter_run_source", "numerical", bench_interpret),
        ("host_numeric_loop_2000", "numerical", bench_numeric_loop),
        ("strings_graphemes", "string", bench_graphemes),
        ("strings_regex_findall", "string", bench_regex),
        ("strings_split_join", "string", bench_string_ops),
        ("marshal_nested_roundtrip", "collection", bench_marshal_roundtrip),
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the suite; JSON report to stdout, token to stderr.

    With an output-directory argument, also writes report.json/report.md.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    results = [
        run_benchmark(name, category, fn, reps=11, warmup=2)
        for name, category, fn in builtin_workloads()
    ]
    report = build_report(results)
    if args:
        out_dir = Path(args[0])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("WHISP152_RUNTIME_BENCH_OK", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
