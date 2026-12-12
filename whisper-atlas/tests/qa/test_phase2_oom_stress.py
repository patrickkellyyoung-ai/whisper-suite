"""Real dual-CUDA/CPU placement and KV eviction stress with exact cleanup.

Device exhaustion is NOT induced on this shared host: tiny real CUDA
allocations run under tight synthetic layer/host/page ceilings. ExpertCache
currently stores Python bytes; its tier tests verify logical LRU accounting,
not physical VRAM residency. KVSwapper supplies the real pinned-RAM transfers.
"""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.kv.kv_swapper import KVSwapper
from atlas.kv.paged_allocator import PagedAllocError, PagedAllocator
from atlas.moe.expert_cache import ExpertCache, ExpertTooLargeError
from atlas.offload.vram_rebalancer import (
    DeviceCeiling, module_storage_bytes, rebalance_layers,
)

dual_cuda = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two actual CUDA devices")


def _cycle(kv_device: str) -> dict:
    torch.manual_seed(435)
    layers = [nn.Linear(64, 64, bias=False) for _ in range(3)]
    input = torch.randn(2, 64)
    with torch.no_grad():
        expected = input
        for layer in layers:
            expected = layer(expected)
    layer_bytes = module_storage_bytes(layers[0])
    result = rebalance_layers(
        layers, [DeviceCeiling("cuda:0", layer_bytes), DeviceCeiling("cuda:1", layer_bytes)]
    )
    assert [item.device for item in result.measurements] == ["cuda:0", "cuda:1", "cpu"]
    assert all(used <= layer_bytes for used in result.used_bytes.values())
    with torch.no_grad():
        actual = input
        for layer in result.layers:
            actual = layer(actual.to(next(layer.parameters()).device))
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-6, rtol=1e-5)

    pages = PagedAllocator(gpu_blocks=2, cpu_blocks=1, tokens_per_block=16)
    blocks = pages.alloc("chat", 32)
    assert len(blocks) == 2
    assert pages.share("chat", "next-turn", 1) == blocks[:1]
    free_before = pages.free_count()
    with pytest.raises(PagedAllocError) as error:
        pages.alloc("cannot-fit", 64)
    assert error.value.code == "oom" and pages.free_count() == free_before

    swapper = KVSwapper(1024 * 1024)
    swapper.create_session("chat", [(1, 1, 32, 64)] * 2, device=kv_device)
    with swapper.activate("chat") as tensors:
        for tensor in tensors:
            tensor.copy_((torch.arange(tensor.numel(), device=kv_device) % 251).reshape(tensor.shape))
        expected_kv = tuple(tensor.cpu() for tensor in tensors)
    del tensors, tensor
    torch.cuda.synchronize(kv_device)
    before = torch.cuda.memory_allocated(kv_device)
    assert swapper.swap("chat")
    freed = before - torch.cuda.memory_allocated(kv_device)
    assert freed >= swapper.status("chat")["nbytes"]
    assert swapper.status("chat")["pinned"]
    with swapper.activate("chat") as tensors:
        for tensor, reference in zip(tensors, expected_kv):
            assert torch.equal(tensor.cpu().view(torch.uint8), reference.view(torch.uint8))
    del tensors, tensor
    swapper.close_session("chat")
    assert swapper.host_bytes == 0
    pages.free("chat")
    assert pages.leaked() == 1
    pages.free("next-turn")
    assert pages.leaked() == 0 and pages.free_count() == 3

    cache = ExpertCache(vram_budget_bytes=32, ram_budget_bytes=64)
    for index in range(8):
        payload = bytes([index]) * 32
        cache.put(str(index), payload)
        stats = cache.stats()
        assert stats["vram_used_bytes"] <= 32 and stats["ram_used_bytes"] <= 64
    assert cache.get("6") == bytes([6]) * 32
    stats = cache.stats()
    assert stats["demotions"] > 0 and stats["dropped"] > 0 and stats["promotions"] > 0
    cache.clear()
    assert cache.stats()["vram_used_bytes"] == cache.stats()["ram_used_bytes"] == 0
    return {"gpu_bytes_freed": freed, "pages_live": pages.leaked(),
            "pinned_bytes_live": swapper.host_bytes,
            "expert_bytes_live": cache.stats()["vram_used_bytes"] + cache.stats()["ram_used_bytes"]}


@dual_cuda
def test_fifty_dual_gpu_cpu_swap_cycles_return_allocator_accounting_to_zero():
    # Warm actual library/allocator paths before leak accounting.
    _cycle("cuda:0")
    gc.collect()
    for device in ("cuda:0", "cuda:1"):
        torch.cuda.synchronize(device)
    baseline = {device: torch.cuda.memory_allocated(device) for device in ("cuda:0", "cuda:1")}
    total_freed = 0
    for index in range(50):
        summary = _cycle(f"cuda:{index % 2}")
        assert summary["pages_live"] == summary["pinned_bytes_live"] == summary["expert_bytes_live"] == 0
        total_freed += summary["gpu_bytes_freed"]
        gc.collect()
        for device, before in baseline.items():
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_allocated(device) == before, (index, device)
    print(f"cycles=50 devices=2 total_swapped_bytes_freed={total_freed} "
          "owned_gpu_bytes_live=0 pages_live=0 pinned_bytes_live=0 logical_expert_bytes_live=0")


@dual_cuda
def test_host_budget_rejection_retains_usable_gpu_session_and_cleans_up():
    device = "cuda:1"
    torch.cuda.synchronize(device)
    baseline = torch.cuda.memory_allocated(device)
    swapper = KVSwapper(0)
    swapper.create_session("blocked", [(1, 1, 16, 16)] * 2, device=device)
    with swapper.activate("blocked") as tensors:
        for tensor in tensors:
            tensor.fill_(7)
    del tensors, tensor
    with pytest.raises(MemoryError, match="budget"):
        swapper.swap("blocked")
    assert not swapper.status("blocked")["swapped"]
    with swapper.activate("blocked") as tensors:
        assert all(torch.equal(tensor, torch.full_like(tensor, 7)) for tensor in tensors)
    del tensors
    swapper.close_session("blocked")
    gc.collect()
    torch.cuda.synchronize(device)
    assert torch.cuda.memory_allocated(device) == baseline
    assert swapper.host_bytes == 0


def test_expert_oversize_and_page_overflow_roll_back_then_recover():
    cache = ExpertCache(16, 32)
    cache.put("good", b"good" * 4)
    before = cache.stats()
    with pytest.raises(ExpertTooLargeError):
        cache.put("bad", bytes(33))
    assert cache.stats() == before and cache.get("good") == b"good" * 4
    cache.clear()
    assert len(cache) == 0
    pages = PagedAllocator(1, 1)
    with pytest.raises(PagedAllocError) as error:
        pages.alloc("too-large", 48)
    assert error.value.code == "oom"
    assert pages.free_count() == 2 and pages.leaked() == 0
    pages.alloc("healthy", 32)
    pages.free("healthy")
    assert pages.free_count() == 2 and pages.leaked() == 0


def main() -> int:
    if torch.cuda.device_count() < 2:
        raise RuntimeError("ATLAS-435 smoke requires two real CUDA devices, not skipped coverage")
    result = pytest.main([__file__, "-q", "-s"])
    if result == 0:
        print("ATLAS_435_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
