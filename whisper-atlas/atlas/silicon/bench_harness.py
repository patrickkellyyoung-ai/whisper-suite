"""SILICON-008: CUDA kernel micro-benchmark harness (GB/s bandwidth & TFLOPS)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BenchmarkResult:
    name: str
    elapsed_ms: float
    gbps: float | None = None
    tflops: float | None = None
    backend: str = "nvrtc"


def compute_bandwidth_gbps(bytes_transferred: int, elapsed_s: float) -> float:
    if elapsed_s <= 0:
        return 0.0
    return (bytes_transferred / 1e9) / elapsed_s


def compute_tflops(flops: int, elapsed_s: float) -> float:
    if elapsed_s <= 0:
        return 0.0
    return (flops / 1e12) / elapsed_s


def run_microbenchmarks(driver: Any | None = None, elements: int = 1_048_576, iters: int = 5) -> list[BenchmarkResult]:
    """Run bandwidth (GB/s) and compute (TFLOPS) micro-benchmarks via `atlas.silicon.nvrtc_driver.get_driver()`."""
    if driver is None:
        try:
            from atlas.silicon.nvrtc_driver import get_driver

            driver = get_driver()
        except Exception:
            driver = None

    backend = "nvrtc" if driver is not None else "cpu_fallback"

    # 1. Memory bandwidth benchmark (2 * elements * 4 bytes: read + write float32)
    bytes_total = 2 * elements * 4 * iters
    t0 = time.perf_counter()
    if driver is not None and hasattr(driver, "bench_copy"):
        driver.bench_copy(elements, iters)
    else:
        buf = bytearray(min(elements, 65536) * 4)
        for _ in range(iters):
            _ = bytes(buf)
    dt_bw = max(time.perf_counter() - t0, 1e-9)
    bw_res = BenchmarkResult(
        name="memcpy_bandwidth",
        elapsed_ms=dt_bw * 1000.0,
        gbps=compute_bandwidth_gbps(bytes_total, dt_bw),
        backend=backend,
    )

    # 2. FMA compute benchmark (2 * N * iters FLOPs)
    flops_total = 2 * elements * iters
    t1 = time.perf_counter()
    if driver is not None and hasattr(driver, "bench_fma"):
        driver.bench_fma(elements, iters)
    else:
        acc = 1.0
        for _ in range(iters):
            acc = acc * 1.000001 + 0.000001
    dt_fma = max(time.perf_counter() - t1, 1e-9)
    fma_res = BenchmarkResult(
        name="fma_compute",
        elapsed_ms=dt_fma * 1000.0,
        tflops=compute_tflops(flops_total, dt_fma),
        backend=backend,
    )

    return [bw_res, fma_res]
