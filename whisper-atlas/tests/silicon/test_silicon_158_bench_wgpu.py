"""Metric accounting and live cross-vendor WGSL benchmark checks."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.bench_wgpu import (
    WgpuComputeDriver, benchmark_adapters, calculate_metrics, validate_options,
)


def test_metric_accounting_and_option_validation():
    metrics = calculate_metrics(elements=100, repeats=2, fma_iterations=4,
                                bandwidth_seconds=0.01, flops_seconds=0.02)
    assert metrics["bytes_moved"] == 2400
    assert metrics["floating_point_operations"] == 1600
    assert metrics["effective_gb_s"] == pytest.approx(2400 / 0.01 / 1e9)
    assert metrics["effective_tflops"] == pytest.approx(1600 / 0.02 / 1e12)
    with pytest.raises(ValueError):
        validate_options(elements=0, repeats=1, fma_iterations=1)
    with pytest.raises(ValueError):
        calculate_metrics(elements=1, repeats=1, fma_iterations=1,
                          bandwidth_seconds=0, flops_seconds=1)


def test_live_vulkan_adapters_execute_validated_memory_and_fp32_kernels():
    adapters = WgpuComputeDriver.list_adapters()
    if not adapters:
        pytest.skip("no wgpu adapters on this host")
    vendors = {("NVIDIA" if "nvidia" in (a.vendor + a.device).casefold() else
                "Intel" if "intel" in (a.vendor + a.device).casefold() else None)
               for a in adapters if a.backend_type.casefold() == "vulkan"}
    vendors.discard(None)
    reports = []
    for vendor in sorted(vendors):
        reports.extend(benchmark_adapters(backend="Vulkan", vendor=vendor,
                                          elements=16384, repeats=2, fma_iterations=8))
    if not reports:
        pytest.skip("no NVIDIA/Intel Vulkan adapters on this host")
    assert {r["adapter"]["vendor"] for r in reports}
    for row in reports:
        assert row["validation"] == "passed"
        assert row["effective_gb_s"] > 0 and row["effective_tflops"] > 0
        assert row["bytes_moved"] == 16384 * 4 * 3 * 2


def main():
    test_metric_accounting_and_option_validation()
    reports = benchmark_adapters(backend="Vulkan", elements=16384, repeats=2, fma_iterations=8)
    if not reports:
        raise RuntimeError("live Vulkan benchmark produced no device results")
    for row in reports:
        if row["validation"] != "passed" or row["effective_gb_s"] <= 0 or row["effective_tflops"] <= 0:
            raise RuntimeError(f"invalid measured benchmark row: {row}")
        print(f"{row['adapter']['device']} / {row['adapter']['backend']}: "
              f"{row['effective_gb_s']:.3f} GB/s, {row['effective_tflops']:.6f} TFLOP/s validated")
    print("SILICON-158 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
