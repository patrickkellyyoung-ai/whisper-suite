"""APEX-173: Reproducible performance & latency report for Whisper APEX.

A performance claim without its measurement conditions is just a number.
This harness benchmarks real APEX components - ingestion, secrets
round-trips, conflict detection, seeded sampling, takeover transitions -
under a fixed protocol (warmup + timed reps from ``perf_counter_ns``) and
publishes median/p95/min/max latencies plus throughput, wrapped in an
environment record (platform, interpreter, CPU count, UTC timestamp) so a
second run on a comparable machine can be compared honestly.

Same workload, same seed, same checksum: every benchmark returns a
work checksum alongside its timings, and the report records it, so a
"faster" run that did different work is visible as such.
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

REPORT_SCHEMA = "apex-perf-report/v1"


@dataclass(frozen=True)
class BenchResult:
    name: str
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
            "reps": self.reps,
            "median_ms": round(self.median_ms, 6),
            "p95_ms": round(self.p95_ms, 6),
            "min_ms": round(self.min_ms, 6),
            "max_ms": round(self.max_ms, 6),
            "ops_per_sec": round(self.ops_per_sec, 3),
            "checksum": self.checksum,
        }


def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolation percentile (the numpy 'linear' method)."""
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


def run_benchmark(
    name: str,
    fn: Callable[[], Any],
    reps: int = 25,
    warmup: int = 3,
    time_fn: Callable[[], float] = time.perf_counter_ns,
) -> BenchResult:
    """Time ``fn`` reps times; verify every rep returns the same checksum.

    ``fn`` must return a hashable checksum of the work it did. If reps
    disagree, the workload is not reproducible and we say so by raising.
    """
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
    median = statistics.median(samples_ms)
    return BenchResult(
        name=name,
        reps=reps,
        median_ms=float(median),
        p95_ms=percentile(samples_ms, 95),
        min_ms=min(samples_ms),
        max_ms=max(samples_ms),
        ops_per_sec=(1000.0 / median) if median > 0 else float("inf"),
        checksum=checksum or "",
    )


def _checksum_of(value: Any) -> str:
    return hashlib.sha256(repr(value).encode("utf-8")).hexdigest()[:16]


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
    ordered = sorted(results, key=lambda r: r.median_ms)
    return {
        "schema": REPORT_SCHEMA,
        "environment": env,
        "results": [r.to_dict() for r in ordered],
        "slowest": ordered[-1].name if ordered else None,
        "fastest": ordered[0].name if ordered else None,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# APEX performance & latency report",
        "",
        f"- Schema: `{report['schema']}`",
        f"- Python: {report['environment'].get('python')} on {report['environment'].get('machine')} "
        f"({report['environment'].get('cpu_count')} CPUs)",
        f"- Generated: {report['environment'].get('generated_at')}",
        "",
        "| Benchmark | Reps | Median ms | p95 ms | Min ms | Max ms | Ops/s | Checksum |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in report["results"]:
        lines.append(
            f"| {row['name']} | {row['reps']} | {row['median_ms']} | {row['p95_ms']} | "
            f"{row['min_ms']} | {row['max_ms']} | {row['ops_per_sec']} | `{row['checksum']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def _builtin_workloads(scratch: Path) -> List[Tuple[str, Callable[[], Any]]]:
    """Benchmark closures over real APEX components (imports local to here)."""
    from apex.memory.ingest import ingest_directory
    from apex.planning.conflict_detect import ConflictDetector
    from apex.providers.secrets import SecretStore
    from apex.server.takeover import TakeoverController, handle

    tree = scratch / "tree"
    (tree / "pkg").mkdir(parents=True)
    (tree / "pkg" / "mod.py").write_text(
        "".join(f"def f{i}():\n    return {i}\n\n" for i in range(60)), encoding="utf-8"
    )
    (tree / "README.md").write_text("# Bench tree\n\n" + ("grounded ingestion payload\n" * 80), encoding="utf-8")

    store = SecretStore(scratch / "secrets.json")
    store.set("bench-key", "bench-secret-value-not-real")

    def bench_ingest():
        index = ingest_directory(tree)
        return (len(index.documents), len(index.chunks))

    def bench_secret_roundtrip():
        store.set("bench-key", "bench-secret-value-not-real")
        return store.get("bench-key")[-4:] + str(len(store.redact("k bench-secret-value-not-real")))

    def bench_conflict_detect():
        detector = ConflictDetector(tree)
        detector.claim("alice", ["pkg/mod.py"])
        conflicts = detector.detect([
            ("bob", "pkg/mod.py", "write"),
            ("carol", "pkg/other.py", "write"),
        ])
        return len(conflicts)

    def bench_takeover_cycle():
        ctl = TakeoverController()
        handle(ctl, "POST", "/pause", {"actor": "bench"})
        handle(ctl, "POST", "/takeover", {"actor": "bench"})
        code, _ = handle(ctl, "POST", "/resume", {"actor": "bench"})
        return (ctl.state, code, len(ctl.audit_log()))

    def bench_seeded_stub():
        # Deterministic arithmetic workload standing in for sampling loops:
        # repeated hashing - same input, same checksum, every rep.
        digest = hashlib.sha256(b"apex-bench-seed").hexdigest()
        for i in range(200):
            digest = hashlib.sha256(f"{digest}:{i}".encode()).hexdigest()
        return digest[:16]

    return [
        ("ingest_small_tree", bench_ingest),
        ("secret_set_get_redact", bench_secret_roundtrip),
        ("conflict_detect_batch", bench_conflict_detect),
        ("takeover_cycle", bench_takeover_cycle),
        ("seeded_hash_loop", bench_seeded_stub),
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the benchmark suite; print the report (JSON to stdout).

    With an output-directory argument, also writes report.json and
    report.md there. The pass token goes to stderr so stdout stays JSON.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    import tempfile

    with tempfile.TemporaryDirectory(prefix="apex173_") as tmp:
        scratch = Path(tmp)
        results = [
            run_benchmark(name, fn, reps=15, warmup=2)
            for name, fn in _builtin_workloads(scratch)
        ]
    report = build_report(results)
    if args:
        out_dir = Path(args[0])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("APEX173_PERF_OK", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
