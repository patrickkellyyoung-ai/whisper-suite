"""REALM ATLAS3-150-R2: NVIDIA/Intel Vulkan dispatch benchmark.

Benchmarks the same real WGSL compute kernel on physical NVIDIA and Intel
Vulkan adapters. Reported latency includes host-to-device upload, dispatch and
readback, so results describe the end-to-end cost visible to this Python API.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver  # noqa: E402

PASS_TOKEN = "ATLAS3_150_R2_CROSS_GPU_OK"
VECTOR_ADD_WGSL = r"""
@group(0) @binding(0) var<storage, read> lhs: array<f32>;
@group(0) @binding(1) var<storage, read> rhs: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
@compute @workgroup_size(128)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < arrayLength(&lhs)) {
        result[i] = lhs[i] + rhs[i];
    }
}
"""


def latency_summary(samples_ms: list[float]) -> dict[str, float]:
    """Return stable median/p95/max metrics and reject invalid samples."""
    if not samples_ms:
        raise ValueError("at least one timing sample is required")
    values = [float(value) for value in samples_ms]
    if any(not np.isfinite(value) or value < 0 for value in values):
        raise ValueError("timings must be finite and non-negative")
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, int(np.ceil(0.95 * len(ordered))) - 1)
    return {
        "samples": len(ordered),
        "median_ms": float(statistics.median(ordered)),
        "p95_ms": ordered[p95_index],
        "max_ms": ordered[-1],
    }


def discover_target_adapters() -> dict[str, Any]:
    adapters = WgpuComputeDriver.list_adapters()
    chosen: dict[str, Any] = {}
    for vendor in ("NVIDIA", "Intel"):
        match = next((adapter for adapter in adapters
                      if vendor.casefold() in (adapter.vendor + " " + adapter.device).casefold()
                      and adapter.backend_type.casefold() == "vulkan"
                      and adapter.adapter_type.casefold() != "cpu"), None)
        if match is None:
            raise RuntimeError(f"required physical {vendor} Vulkan adapter is unavailable")
        chosen[vendor.lower()] = get_wgpu_driver(
            adapter_index=match.index, prefer_backend="Vulkan"
        )
        info = chosen[vendor.lower()].info
        if info.backend_type.casefold() != "vulkan" or vendor.casefold() not in info.device.casefold():
            raise RuntimeError(f"adapter selection mismatch: expected {vendor} Vulkan, got {info}")
    return chosen


def _dispatch_once(driver: Any, pipeline: Any, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lhs = driver.create_storage_buffer(left, read_only=True)
    rhs = driver.create_storage_buffer(right, read_only=True)
    out = driver.create_empty_storage_buffer(left.nbytes)
    driver.dispatch(pipeline, [lhs, rhs, out], ((left.size + 127) // 128, 1, 1))
    return driver.read_buffer(out, np.float32, (left.size,))


def benchmark_adapter(driver: Any, *, sizes: tuple[int, ...] = (4096, 262144),
                      warmups: int = 3, repeats: int = 15,
                      seed: int = 150) -> dict[str, Any]:
    if not sizes or any(not isinstance(size, int) or size < 1 for size in sizes):
        raise ValueError("sizes must contain positive integers")
    if warmups < 0 or repeats < 3:
        raise ValueError("warmups must be non-negative and repeats must be at least 3")

    pipeline = driver.compile_compute(VECTOR_ADD_WGSL)
    rng = np.random.default_rng(seed)
    results = []
    for size in sizes:
        left = rng.standard_normal(size).astype(np.float32)
        right = rng.standard_normal(size).astype(np.float32)
        expected = left + right
        for _ in range(warmups):
            actual = _dispatch_once(driver, pipeline, left, right)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6)

        samples = []
        max_abs_error = 0.0
        for _ in range(repeats):
            start = time.perf_counter_ns()
            actual = _dispatch_once(driver, pipeline, left, right)
            elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
            np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6)
            max_abs_error = max(max_abs_error, float(np.max(np.abs(actual - expected))))
            samples.append(elapsed_ms)

        timing = latency_summary(samples)
        transferred_bytes = size * np.dtype(np.float32).itemsize * 3
        timing.update({
            "elements": size,
            "transfer_bytes": transferred_bytes,
            "effective_gb_s_p50": transferred_bytes / (timing["median_ms"] * 1_000_000),
            "max_abs_error": max_abs_error,
        })
        results.append(timing)

    info = driver.info
    return {
        "device": info.device,
        "vendor": info.vendor,
        "backend": info.backend_type,
        "adapter_type": info.adapter_type,
        "results": results,
        "numerical_parity": all(item["max_abs_error"] <= 2e-6 for item in results),
    }


def run_benchmark(*, warmups: int = 3, repeats: int = 15,
                  sizes: tuple[int, ...] = (4096, 262144)) -> dict[str, Any]:
    adapters = discover_target_adapters()
    reports = {
        vendor: benchmark_adapter(driver, sizes=sizes, warmups=warmups,
                                  repeats=repeats, seed=150)
        for vendor, driver in adapters.items()
    }
    passed = all(report["numerical_parity"] for report in reports.values())
    for report in reports.values():
        passed = passed and report["backend"].casefold() == "vulkan"
    return {"ticket": "ATLAS3-150-R2", "reports": reports, "passed": bool(passed)}


def test_latency_summary_handles_small_samples_and_rejects_bad_values() -> None:
    summary = latency_summary([3.0, 1.0, 2.0])
    assert summary == {"samples": 3, "median_ms": 2.0, "p95_ms": 3.0, "max_ms": 3.0}
    for bad in ([], [-1.0], [float("nan")], [float("inf")]):
        try:
            latency_summary(bad)
        except ValueError:
            continue
        raise AssertionError(f"invalid timing sample accepted: {bad}")


def test_nvidia_and_intel_vulkan_dispatch_correctly_and_report_latency() -> None:
    report = run_benchmark(warmups=2, repeats=5, sizes=(257, 8193))
    assert report["ticket"] == "ATLAS3-150-R2"
    assert report["passed"] is True
    assert set(report["reports"]) == {"nvidia", "intel"}
    for vendor, result in report["reports"].items():
        assert vendor in result["device"].casefold()
        assert result["backend"].casefold() == "vulkan"
        assert result["numerical_parity"] is True
        assert len(result["results"]) == 2
        assert all(row["samples"] == 5 and row["p95_ms"] >= row["median_ms"]
                   and row["max_abs_error"] <= 2e-6 for row in result["results"])


def main() -> int:
    import pytest

    result = pytest.main([str(Path(__file__).resolve()), "-q"])
    if result != pytest.ExitCode.OK:
        return int(result)
    report = run_benchmark()
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["passed"]:
        return 1
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
