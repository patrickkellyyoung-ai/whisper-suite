"""Actual GPU paged/Q8 cache contents, payload savings and attention parity."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch
from torch.nn import functional as F

from atlas.silicon.kernels.flash_decode_cu import flash_decode
from atlas.silicon.kv_q8_cu import QuantizedKVCacheQ8
from atlas.silicon.nvrtc_driver import get_driver
from atlas.silicon.paged_kv import PagedKVCache


def _unpack(raw):
    data = bytes(raw.cpu().flatten().tolist())
    values = []
    for offset in range(0, len(data), 34):
        scale = struct.unpack_from("<e", data, offset)[0]
        codes = struct.unpack_from("<32b", data, offset + 2)
        values.extend(scale * code for code in codes)
    return torch.tensor(values, dtype=torch.float32)


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
def test_paged_interleaved_sequences_partial_blocks_and_capacity(device):
    get_driver()
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        cache = PagedKVCache(4, 3, 2, 32, device=f"cuda:{device}")
        originals = {10: [], 20: []}
        for token in range(7):
            for seq in ((10, 20) if token < 3 else (10,)):
                key = torch.arange(64, device=cache.device, dtype=torch.float32).reshape(2, 32) + seq * 100 + token
                value = key * -.5
                cache.append_token(seq, key, value)
                originals[seq].append((key.clone(), value.clone()))
        for seq, records in originals.items():
            keys, values = cache.gather(seq)
            torch.testing.assert_close(keys, torch.stack([record[0] for record in records]), rtol=0, atol=0)
            torch.testing.assert_close(values, torch.stack([record[1] for record in records]), rtol=0, atol=0)
        used = [block for table in cache.seq_tables.values() for block in table]
        assert len(used) == len(set(used)) == 4 and not cache.free_blocks
        before = {seq: list(table) for seq, table in cache.seq_tables.items()}
        with pytest.raises(RuntimeError, match="free blocks"):
            cache.append_token(30, key, value)
        assert cache.seq_tables == before
        assert cache.gather(999)[0].shape == (0, 2, 32)
        pool_bytes = cache.k_pool.untyped_storage().nbytes() + cache.v_pool.untyped_storage().nbytes()
        padded_baseline = torch.empty((2, 2, 7, 2, 32), device=cache.device)
        padded_bytes = padded_baseline.untyped_storage().nbytes()
        assert pool_bytes == 6144 < padded_bytes == 7168
    print(f"REAL_GPU_PAGED_KV_OK device={device} sequences=2 tokens=10 physical_blocks=4 "
          f"pool_payload_bytes={pool_bytes} padded_payload_bytes={padded_bytes}")


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
def test_q8_packed_values_storage_savings_and_decode_equivalence(device):
    generator = torch.Generator().manual_seed(80)
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        cache = QuantizedKVCacheQ8(2, 32, device=f"cuda:{device}")
        keys = torch.randn((19, 2, 32), generator=generator).to(cache.device)
        values = torch.randn((19, 2, 32), generator=generator).to(cache.device)
        keys[0].zero_()
        for key, value in zip(keys, values):
            cache.append(key, value)
        gathered_k, gathered_v = cache.gather()
        for actual, blocks in ((gathered_k, cache.k_blocks), (gathered_v, cache.v_blocks)):
            expected = _unpack(torch.cat(blocks))
            torch.testing.assert_close(actual.cpu().flatten(), expected, rtol=0, atol=0)
        assert torch.isfinite(gathered_k).all() and torch.count_nonzero(gathered_k[0]) == 0
        torch.testing.assert_close(gathered_k, keys, rtol=0, atol=.03)
        torch.testing.assert_close(gathered_v, values, rtol=0, atol=.03)
        packed_bytes = sum(block.untyped_storage().nbytes() for block in cache.k_blocks + cache.v_blocks)
        fp16_bytes = (keys.numel() + values.numel()) * 2
        assert packed_bytes == 19 * 2 * 2 * 34
        assert fp16_bytes / packed_bytes == pytest.approx(64 / 34)
        q = torch.randn((1, 4, 32), generator=generator).to(cache.device)
        k = gathered_k.permute(1, 0, 2).unsqueeze(0).contiguous()
        v = gathered_v.permute(1, 0, 2).unsqueeze(0).contiguous()
        actual = flash_decode(q, k, v)
        expected = F.scaled_dot_product_attention(q.cpu().double().unsqueeze(2),
                                                k.cpu().double().repeat_interleave(2, 1),
                                                v.cpu().double().repeat_interleave(2, 1)).squeeze(2)
        torch.testing.assert_close(actual.cpu().double(), expected, atol=3e-6, rtol=3e-5)
    print(f"REAL_GPU_Q8_KV_OK device={device} tokens=19 packed_payload_bytes={packed_bytes} "
          f"fp16_payload_bytes={fp16_bytes} payload_reduction={fp16_bytes / packed_bytes:.4f}x")


def test_bad_append_preserves_allocator_and_kv_pair_counts():
    paged = PagedKVCache(2, 3, 2, 32, device="cpu")
    key = torch.ones((2, 32))
    with pytest.raises(ValueError):
        paged.append_token(7, key, torch.ones((2, 31)))
    assert paged.free_blocks == [0, 1] and not paged.seq_tables and not paged.seq_lens
    quantized = QuantizedKVCacheQ8(2, 32, device="cpu")
    with pytest.raises(ValueError):
        quantized.append(key, torch.ones((2, 31)))
    assert not quantized.k_blocks and not quantized.v_blocks
    with pytest.raises(ValueError):
        quantized.append(key, torch.full_like(key, float("inf")))
    assert not quantized.k_blocks and not quantized.v_blocks
    with pytest.raises(ValueError, match="scale"):
        quantized.append(key, torch.full_like(key, 1e9))
    assert not quantized.k_blocks and not quantized.v_blocks
    quantized.append(torch.zeros_like(key), torch.full_like(key, 1e-8))
    zero, tiny = quantized.gather()
    assert torch.equal(zero, torch.zeros_like(zero))
    assert torch.isfinite(tiny).all() and tiny.abs().max().item() <= 1e-8


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
def test_cache_handoff_between_caller_streams_and_device_restoration(device):
    target = torch.device("cuda", device)
    paged = PagedKVCache(2, 2, 2, 32, device=target)
    quantized = QuantizedKVCacheQ8(2, 32, device=target)
    producer, consumer = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
    producer.wait_stream(torch.cuda.current_stream(target))
    with torch.cuda.stream(producer):
        key = torch.full((2, 32), 3.25, device=target)
        quantized.append(key, -key)
        torch.cuda._sleep(10_000_000)
        paged.append_token(1, key, -key)
    with torch.cuda.device(1 - device if torch.cuda.device_count() == 2 else device):
        before_call = torch.cuda.current_device()
        gathered = paged.gather(1)
        quantized.gather()
        assert torch.cuda.current_device() == before_call
    with torch.cuda.stream(consumer):
        for cache_output in (paged.gather(1), quantized.gather()):
            torch.testing.assert_close(cache_output[0], torch.full((1, 2, 32), 3.25, device=target),
                                       rtol=0, atol=.02)
            torch.testing.assert_close(cache_output[1], torch.full((1, 2, 32), -3.25, device=target),
                                       rtol=0, atol=.02)
    torch.testing.assert_close(gathered[0].cpu(), torch.full((1, 2, 32), 3.25), rtol=0, atol=0)


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("SILICON-080 acceptance requires live CUDA; no skip or mock")
    result = pytest.main([__file__, "-q", "-s"])
    if result == 0:
        print("SILICON_080_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
