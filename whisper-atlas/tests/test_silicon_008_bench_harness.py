"""SILICON-008: Tests for CUDA kernel micro-benchmark harness (GB/s & TFLOPS)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.bench_harness import (
    compute_bandwidth_gbps,
    compute_tflops,
    run_microbenchmarks,
)


def test_metric_math() -> None:
    assert abs(compute_bandwidth_gbps(1_000_000_000, 0.5) - 2.0) < 1e-9
    assert abs(compute_tflops(2_000_000_000_000, 1.0) - 2.0) < 1e-9


def test_run_microbenchmarks() -> None:
    results = run_microbenchmarks(elements=16384, iters=3)
    assert len(results) == 2
    assert results[0].name == "memcpy_bandwidth" and results[0].gbps is not None and results[0].gbps > 0
    assert results[1].name == "fma_compute" and results[1].tflops is not None and results[1].tflops > 0


def main() -> int:
    test_metric_math()
    test_run_microbenchmarks()
    print("SILICON-008 PASS: CUDA kernel micro-benchmark harness (GB/s & TFLOPS) verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
