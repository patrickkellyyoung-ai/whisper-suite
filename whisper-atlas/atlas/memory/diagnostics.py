"""Live memory accounting, keeping mapped address space separate from residency.

CPU RSS is process-wide, CUDA counters are process allocator counters, and KV
bytes are a subset of those allocations, not an additional memory charge.
"""
from __future__ import annotations

import json
import mmap
import sys
from pathlib import Path
from typing import Iterable, Protocol

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import psutil
import torch

from atlas.backends.torch_cuda_device import allocator_info


class KVAllocation(Protocol):
    device: object

    @property
    def nbytes(self) -> int: ...


def memory_snapshot(
    mappings: Iterable[mmap.mmap] = (),
    kv_caches: Iterable[KVAllocation] = (),
) -> dict:
    """Measure this process without reading or faulting mapped weight pages.

    Pass the live mappings and sessions owned by the runtime. Repeated
    references are counted once; separate mappings of a file each occupy virtual
    address space. Freed caches report zero through their public ``nbytes`` API.
    Probe errors propagate rather than becoming invented zero measurements.
    """
    unique_mappings = {id(mapping): mapping for mapping in mappings}
    virtual_bytes = sum(len(mapping) for mapping in unique_mappings.values())
    gpu = {}
    if torch.cuda.is_available():
        gpu = {
            f"cuda:{index}": allocator_info(index)
            for index in range(torch.cuda.device_count())
        }
    kv_by_device: dict[str, int] = {"cpu": 0, **{name: 0 for name in gpu}}
    for cache in {id(cache): cache for cache in kv_caches}.values():
        size = cache.nbytes
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ValueError("KV cache nbytes must be a non-negative integer")
        device = torch.device(cache.device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        name = str(device)
        if name not in kv_by_device:
            raise ValueError(f"KV cache has unsupported or unavailable device {name}")
        kv_by_device[name] += size
    return {
        "mmap_virtual_bytes": virtual_bytes,
        "cpu_resident_bytes": int(psutil.Process().memory_info().rss),
        "gpu": gpu,
        "kv_cache_bytes": sum(kv_by_device.values()),
        "kv_cache_bytes_by_device": kv_by_device,
        "scope": {
            "mmap_virtual_bytes": "supplied live mappings; virtual address space, not physical RAM",
            "cpu_resident_bytes": "whole process RSS, including resident file-backed pages",
            "gpu": "whole process PyTorch allocator; allocated includes CUDA KV caches",
            "kv_cache_bytes": "supplied live sessions; subset of CPU/GPU memory, not additive",
        },
    }


def main() -> int:
    from atlas.backends.torch_kv_cache import SessionKVCache

    with mmap.mmap(-1, 64 * 1024 * 1024) as mapping:
        before = memory_snapshot([mapping, mapping])
        assert before["mmap_virtual_bytes"] == len(mapping)
        assert before["cpu_resident_bytes"] > 0
        assert before["kv_cache_bytes"] == 0
        caches = [
            SessionKVCache(n_layers=1, n_kv_heads=1, max_seq_len=64,
                           head_dim=16, device=name)
            for name in before["gpu"]
        ]
        try:
            live = memory_snapshot([mapping], caches + caches)
            assert live["kv_cache_bytes"] == sum(cache.nbytes for cache in caches)
            for cache in caches:
                name = str(cache.device)
                assert live["kv_cache_bytes_by_device"][name] == cache.nbytes
                assert live["gpu"][name]["allocated_bytes"] >= cache.nbytes
            print(json.dumps(live, indent=2))
        finally:
            for cache in caches:
                cache.free()
        assert memory_snapshot([mapping], caches)["kv_cache_bytes"] == 0
    print("ATLAS-210 PASS: live RSS, virtual mappings, per-GPU allocations and KV release verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
