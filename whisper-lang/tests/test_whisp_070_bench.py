"""WHISP-070: Test compiler & native runtime benchmark suite."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bench_whisper_lang import run_benchmark


def test_benchmark_metrics() -> None:
    metrics = run_benchmark(iters=10)
    assert metrics["parse_ms"] > 0.0
    assert metrics["sema_ms"] > 0.0
    assert metrics["codegen_ms"] > 0.0
    assert metrics["vm_ms"] > 0.0
    assert metrics["c_code_bytes"] > 0
    assert metrics["vm_result"] == 22


if __name__ == "__main__":
    test_benchmark_metrics()
    print("WHISP-070 PASS: Compiler & runtime benchmark suite recorded valid JSON metrics.")
