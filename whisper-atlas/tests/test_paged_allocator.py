"""Acceptance tests for the paged KV allocator."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.kv.paged_allocator import PagedAllocError, PagedAllocator


def test_alloc_uses_whole_blocks():
    alloc = PagedAllocator(gpu_blocks=3, cpu_blocks=0, tokens_per_block=16)
    ids = alloc.alloc("s", 17)
    assert len(ids) == 2
    assert alloc.free_count() == 1


def test_free_and_refcount():
    alloc = PagedAllocator(gpu_blocks=2, cpu_blocks=0)
    ids = alloc.alloc("a", 16)
    shared = alloc.share("a", "b", 1)
    assert shared == ids
    assert alloc._blocks[ids[0]].refcount == 2
    alloc.free("a")
    assert alloc.leaked() == 1
    assert alloc.free_count() == 1
    alloc.free("b")
    assert alloc.leaked() == 0
    assert alloc.free_count() == 2


def test_oom_returns_pages_and_zero_leak_after_free():
    alloc = PagedAllocator(gpu_blocks=1, cpu_blocks=1)
    alloc.alloc("a", 16)
    alloc.alloc("b", 16)
    try:
        alloc.alloc("c", 16)
        raise AssertionError("expected oom")
    except PagedAllocError as exc:
        assert exc.code == "oom"
    alloc.free("a")
    alloc.free("b")
    assert alloc.leaked() == 0
    assert alloc.free_count() == 2


def test_cpu_fallback_when_gpu_is_full():
    alloc = PagedAllocator(gpu_blocks=1, cpu_blocks=1)
    alloc.alloc("gpu", 16, prefer="gpu")
    cpu_ids = alloc.alloc("cpu", 16, prefer="gpu")
    assert alloc._blocks[cpu_ids[0]].pool == "cpu"
    alloc.free("gpu")
    alloc.free("cpu")
    assert alloc.leaked() == 0
