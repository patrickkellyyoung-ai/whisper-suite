"""Quantized MatVec micro-benchmark harness: GB/s and tok/s estimator.

Decode-time matrix-vector products are memory-bound: every generated token streams the
full quantized weight set through the GPU once. This module measures that directly:

* `time_callable` runs warm-up calls, then timed repeats, and reports the median, min and
  max wall-clock seconds. The clock is injectable so the logic can be tested exactly.
* `achieved_gbps` turns bytes moved and seconds into GB/s (10**9 bytes per GB).
* `estimate_tok_s` predicts decode throughput from a measured bandwidth: for a model whose
  per-token weight traffic is W bytes, tok/s = (bandwidth * efficiency) / W.
* `bench_q4k_cpu_matvec` is a real benchmark of the Q4_K reference matvec in q4k_unpack.py,
  reporting the GB/s it sustains on this host.

Deliverable: whisper_atlas/atlas/native/gguf/quant_bench.py
"""
from __future__ import annotations

import os
import statistics
import sys
import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

GB = 1_000_000_000


@dataclass(frozen=True)
class TimingStats:
    median_s: float
    min_s: float
    max_s: float
    repeats: int


def time_callable(
    fn: Callable[[], object],
    *,
    warmup: int = 2,
    repeats: int = 5,
    clock: Callable[[], float] = time.perf_counter,
) -> TimingStats:
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if warmup < 0:
        raise ValueError("warmup must be non-negative")
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        t0 = clock()
        fn()
        samples.append(clock() - t0)
    for s in samples:
        if s < 0:
            raise ValueError("clock went backwards")
    return TimingStats(
        median_s=statistics.median(samples),
        min_s=min(samples),
        max_s=max(samples),
        repeats=repeats,
    )


def achieved_gbps(bytes_moved: float, seconds: float) -> float:
    if seconds <= 0:
        raise ValueError("seconds must be positive")
    if bytes_moved < 0:
        raise ValueError("bytes_moved must be non-negative")
    return bytes_moved / seconds / GB


def estimate_tok_s(weight_bytes_per_token: float, bandwidth_gbps: float, efficiency: float = 1.0) -> float:
    """Bandwidth-bound decode estimate: each token streams every weight byte once."""
    if weight_bytes_per_token <= 0:
        raise ValueError("weight_bytes_per_token must be positive")
    if bandwidth_gbps <= 0:
        raise ValueError("bandwidth_gbps must be positive")
    if not 0 < efficiency <= 1:
        raise ValueError("efficiency must be in (0, 1]")
    return (bandwidth_gbps * GB * efficiency) / weight_bytes_per_token


@dataclass(frozen=True)
class BenchResult:
    label: str
    bytes_moved: int
    timing: TimingStats
    gbps: float


def run_bench(
    label: str,
    fn: Callable[[], object],
    bytes_moved: int,
    *,
    warmup: int = 2,
    repeats: int = 5,
    clock: Callable[[], float] = time.perf_counter,
) -> BenchResult:
    timing = time_callable(fn, warmup=warmup, repeats=repeats, clock=clock)
    return BenchResult(label, bytes_moved, timing, achieved_gbps(bytes_moved, timing.median_s))


def bench_q4k_cpu_matvec(rows: int = 256, blocks_per_row: int = 8, repeats: int = 3) -> BenchResult:
    """Benchmark the Q4_K reference matvec in q4k_unpack.py on this host's CPU."""
    import q4k_unpack as Q

    rng = np.random.default_rng(0)
    n_blocks = rows * blocks_per_row
    raw = bytearray()
    for _ in range(n_blocks):
        raw += Q._pack_block(
            0.01,
            0.005,
            rng.integers(0, 64, size=8),
            rng.integers(0, 64, size=8),
            rng.integers(0, 16, size=256),
        )
    raw = bytes(raw)
    x = rng.standard_normal(blocks_per_row * Q.BLOCK_WEIGHTS).astype(np.float32)

    def run() -> None:
        w = Q.unpack_q4k(raw, n_blocks).reshape(rows, blocks_per_row * Q.BLOCK_WEIGHTS)
        _ = w @ x

    return run_bench("q4k_cpu_matvec", run, len(raw), warmup=1, repeats=repeats)


def format_report(results: list[BenchResult], bandwidth_gbps: Optional[float] = None) -> str:
    lines = [f"{'label':<22}{'bytes':>14}{'median_ms':>12}{'GB/s':>10}"]
    for r in results:
        lines.append(
            f"{r.label:<22}{r.bytes_moved:>14}{r.timing.median_s * 1e3:>12.3f}{r.gbps:>10.3f}"
        )
    if bandwidth_gbps is not None:
        lines.append(f"decode estimate at {bandwidth_gbps:.1f} GB/s: see estimate_tok_s()")
    return "\n".join(lines)


def main() -> int:
    """Run the Q4_K CPU benchmark and check the harness reports sane numbers."""
    result = bench_q4k_cpu_matvec()
    print(format_report([result]))
    assert result.timing.median_s > 0 and result.gbps > 0
    assert estimate_tok_s(4 * GB, 100.0) == 25.0
    print("QUANT_BENCH_SELFTEST: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
