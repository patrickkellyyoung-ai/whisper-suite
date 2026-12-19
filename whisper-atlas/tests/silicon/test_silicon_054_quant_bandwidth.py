"""SILICON-054 Acceptance Test: Memory bandwidth roof-line profiler across quantized CUDA kernels."""
from __future__ import annotations

import torch

from benchmarks.silicon_quant_bandwidth import (
    measure_empirical_roofline_gb_s,
    profile_quant_kernels,
)


def test_silicon_054_empirical_roofline_and_quant_profiler() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required for SILICON-054"

    roof = measure_empirical_roofline_gb_s(device_idx=0, mb=16, iters=10)
    assert roof > 10.0, f"Unexpectedly low empirical DRAM roof-line: {roof:.2f} GB/s"

    report = profile_quant_kernels(device_idx=0, rows=2048, cols=2048, iters=8)
    assert report["empirical_roofline_gb_s"] > 10.0
    results = report["results"]
    qtypes = [r["quant_type"] for r in results]
    assert qtypes == ["Q8_0", "Q4_0", "Q4_K", "Q6_K", "IQ4_XS"]

    for r in results:
        assert r["achieved_gb_s"] > 1.0, f"Low bandwidth for {r['quant_type']}: {r}"
        assert r["gflops"] > 0.5, f"Low GFLOP/s for {r['quant_type']}: {r}"
        assert 0.0 < r["roofline_pct"] <= 200.0
        assert r["arithmetic_intensity"] > 0.0
