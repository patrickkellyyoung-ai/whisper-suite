"""SILICON-006: Zero-copy VRAM slab allocator & fragmentation monitor.

Validates the VRAM arena allocator with real CUDA allocation.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import os
os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
import pytest

from atlas.silicon.vram_arena import VramArena, FragmentationStats


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_vram_arena_allocate_free():
    """Test basic allocate/free operations."""
    arena = VramArena(device=0)
    stats = arena.stats()
    assert stats.used_bytes == 0
    assert stats.free_bytes == stats.total_bytes

    s1 = arena.allocate(1024 * 1024, tag="test1")
    assert s1 is not None
    assert s1.size == 1024 * 1024
    assert s1.tag == "test1"

    stats = arena.stats()
    assert stats.used_bytes == 1024 * 1024

    arena.free(s1)
    stats = arena.stats()
    assert stats.used_bytes == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_vram_arena_fragmentation():
    """Test fragmentation tracking."""
    arena = VramArena(device=0)

    # Allocate 3 slabs
    s1 = arena.allocate(1024 * 1024, tag="a")
    s2 = arena.allocate(1024 * 1024, tag="b")
    s3 = arena.allocate(1024 * 1024, tag="c")

    # Free middle slab - creates fragmentation
    arena.free(s2)

    stats = arena.stats()
    assert stats.used_bytes == 2 * 1024 * 1024
    assert stats.num_free_slabs >= 2  # middle + remainder
    assert stats.fragmentation_ratio > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_vram_arena_reset():
    """Test arena reset."""
    arena = VramArena(device=0)
    arena.allocate(1024 * 1024, tag="test")
    arena.reset()

    stats = arena.stats()
    assert stats.used_bytes == 0
    assert stats.free_bytes == stats.total_bytes
    assert stats.num_slabs == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_vram_arena_oversize():
    """Test allocation larger than available memory returns None."""
    arena = VramArena(device=0, total_bytes=1024 * 1024)  # 1 MB arena
    result = arena.allocate(2 * 1024 * 1024, tag="too_big")
    assert result is None


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-006 PASS: VRAM slab allocator verified")
    raise SystemExit(rc)
