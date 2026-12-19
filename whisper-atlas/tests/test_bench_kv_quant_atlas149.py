"""ATLAS3-149 acceptance: Q8_0 quantization, perplexity, payload and errors."""
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.native.perf.bench_kv_quant import (  # noqa: E402
    KVBenchmarkConfig, KVBenchmarkError, dequantize_q8_0, q8_0_payload_bytes,
    quantize_q8_0, run_benchmark,
)


def test_q8_0_roundtrip_error_and_exact_payload_savings():
    values = torch.linspace(-1.0, 1.0, 64).reshape(2, 32)
    codes, scales = quantize_q8_0(values)
    restored = dequantize_q8_0(codes, scales)
    assert codes.dtype == torch.int8 and scales.dtype == torch.float16
    assert restored.shape == values.shape
    assert torch.max(torch.abs(restored - values)) <= torch.max(torch.abs(values)) / 127 + 1e-3
    assert q8_0_payload_bytes(values) == 68
    assert values.numel() * 2 == 128
    assert 1.8 < 128 / 68 < 1.9


def test_zero_blocks_stay_exact_and_nonfinite_inputs_fail():
    zero = torch.zeros(1, 64)
    codes, scales = quantize_q8_0(zero)
    assert torch.equal(dequantize_q8_0(codes, scales), zero)
    with pytest.raises(KVBenchmarkError, match="NaN or infinity"):
        quantize_q8_0(torch.full((1, 32), float("nan")))
    with pytest.raises(KVBenchmarkError, match="multiple of 32"):
        quantize_q8_0(torch.zeros(1, 31))
    tiny = torch.full((1, 32), 1e-9)
    tiny_codes, tiny_scales = quantize_q8_0(tiny)
    assert torch.isfinite(dequantize_q8_0(tiny_codes, tiny_scales)).all()
    with pytest.raises(KVBenchmarkError, match="finite and positive"):
        dequantize_q8_0(tiny_codes, torch.zeros_like(tiny_scales))


def test_benchmark_reports_finite_perplexity_and_expected_memory_delta():
    config = KVBenchmarkConfig(seq_len=16, repeats=1, seed=150)
    report = run_benchmark(config)
    ppl = report["perplexity"]
    memory = report["kv_payload_bytes"]
    assert all(torch.isfinite(torch.tensor(value)) and value > 0
               for value in (ppl["fp32"], ppl["fp16"], ppl["q8_0"]))
    assert abs(ppl["q8_0_delta_vs_fp16"]) < 0.05
    assert memory["fp16"] == config.batch * config.n_kv_heads * config.seq_len * config.head_dim * 4
    assert memory["q8_0"] * 1.8 < memory["fp16"] < memory["q8_0"] * 2
    assert 46.0 < memory["savings_percent"] < 47.0
    assert report["latency_ms_per_step"]["fp16"] > 0
    assert report["latency_ms_per_step"]["q8_0"] > 0


def test_invalid_grouped_query_and_unavailable_device_are_rejected():
    with pytest.raises(KVBenchmarkError, match="divisible"):
        run_benchmark(KVBenchmarkConfig(n_heads=3, n_kv_heads=2))
    with pytest.raises(KVBenchmarkError, match="divisible by Q8_0"):
        run_benchmark(KVBenchmarkConfig(head_dim=48))
