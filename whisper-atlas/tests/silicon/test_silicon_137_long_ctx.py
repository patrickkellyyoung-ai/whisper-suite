"""Live 8K/32K Q8 cache reconstruction, decode and process-local VRAM evidence."""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch

from atlas.silicon.kernels.flash_decode_cu import flash_decode
from atlas.silicon.kv_q8_cu import QuantizedKVCacheQ8
from atlas.silicon.nvrtc_driver import get_driver


def _reference_q8(values):
    blocks = values.double().reshape(-1, 32)
    scales = (blocks.abs().amax(dim=1, keepdim=True) / 127).half().double()
    return (torch.round(blocks / scales).clamp(-127, 127) * scales).reshape(values.shape)


def _checkpoint(cache, token_count, key_fixture, value_fixture, baseline_allocated):
    device = cache.device
    torch.cuda.synchronize(device)
    steady_bytes = torch.cuda.memory_allocated(device) - baseline_allocated
    payload_bytes = sum(block.untyped_storage().nbytes() for block in cache.k_blocks + cache.v_blocks)
    assert len(cache.k_blocks) == len(cache.v_blocks) == token_count
    assert payload_bytes == token_count * 2 * 8 * 128 // 32 * 34
    before_baseline = torch.cuda.memory_allocated(device)
    fp16_baseline = torch.empty((2, token_count, 8, 128), device=device, dtype=torch.float16)
    fp16_allocated = torch.cuda.memory_allocated(device) - before_baseline
    assert fp16_baseline.untyped_storage().nbytes() == token_count * 2 * 8 * 128 * 2
    del fp16_baseline
    assert payload_bytes < steady_bytes < fp16_allocated

    torch.cuda.reset_peak_memory_stats(device)
    keys, values = cache.gather()
    assert keys.shape == values.shape == (token_count, 8, 128)
    assert torch.isfinite(keys).all().item() and torch.isfinite(values).all().item()
    max_error = 0.0
    for start in range(0, token_count, 512):
        stop = min(start + 512, token_count)
        positions = torch.arange(start, stop)
        for actual, fixture in ((keys, key_fixture), (values, value_fixture)):
            expected = fixture.index_select(0, positions % len(fixture))
            error = (actual[start:stop].cpu() - expected).abs().max().item()
            max_error = max(max_error, error)
            assert error < .03, (start, stop, error)

    counts = torch.full((len(value_fixture),), token_count // len(value_fixture), dtype=torch.float64)
    counts[:token_count % len(value_fixture)] += 1
    reference = (_reference_q8(value_fixture) * counts[:, None, None]).sum(dim=0) / token_count
    query = torch.zeros((1, 1, 128), device=device)
    for head in range(8):
        actual = flash_decode(query, keys[:, head].unsqueeze(0).unsqueeze(0),
                              values[:, head].unsqueeze(0).unsqueeze(0))
        torch.testing.assert_close(actual.cpu().double().flatten(), reference[head],
                                   atol=5e-5, rtol=2e-4)
    torch.cuda.synchronize(device)
    peak_delta = torch.cuda.max_memory_allocated(device) - baseline_allocated
    assert peak_delta >= steady_bytes + keys.numel() * keys.element_size() * 2
    print(json.dumps({
        "device": str(device), "tokens": token_count, "kv_heads": 8, "head_dim": 128,
        "packed_tensor_payload_bytes": payload_bytes, "q8_steady_torch_allocated_delta": steady_bytes,
        "fp16_torch_allocation_bytes": fp16_allocated,
        "gather_decode_peak_torch_allocated_delta": peak_delta,
        "max_reconstruction_absolute_error": max_error,
        "scope": "one cache layer; process-local PyTorch allocations, not total VRAM or model certification",
    }), flush=True)


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
def test_real_8192_and_32768_token_cache_stability_and_vram(device):
    get_driver()
    generator = torch.Generator().manual_seed(137)
    key_fixture = torch.randn((257, 8, 128), generator=generator)
    value_fixture = torch.randn((251, 8, 128), generator=generator)
    with torch.cuda.device(device):
        target = torch.device("cuda", device)
        gpu_keys, gpu_values = key_fixture.to(target), value_fixture.to(target)
        warm = QuantizedKVCacheQ8(8, 128, device=target)
        warm.append(gpu_keys[0], gpu_values[0])
        warm.gather()
        del warm
        gc.collect()
        torch.cuda.synchronize(target)
        baseline_allocated = torch.cuda.memory_allocated(target)
        cache = QuantizedKVCacheQ8(8, 128, device=target)
        for token in range(32768):
            cache.append(gpu_keys[token % len(key_fixture)], gpu_values[token % len(value_fixture)])
            if token + 1 in (8192, 32768):
                _checkpoint(cache, token + 1, key_fixture, value_fixture, baseline_allocated)
        del cache
        gc.collect()
        torch.cuda.synchronize(target)
        assert torch.cuda.memory_allocated(target) == baseline_allocated


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("SILICON-137 requires live CUDA; no simulated or skipped acceptance")
    result = pytest.main([__file__, "-q", "-s"])
    if result == 0:
        print("SILICON_137_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
