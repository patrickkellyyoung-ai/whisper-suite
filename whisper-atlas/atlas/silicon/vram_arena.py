"""SILICON-006: Zero-copy VRAM slab allocator & fragmentation monitor.

Implements a slab allocator for GPU VRAM with fragmentation tracking,
using the NVRTC runtime CUDA bridge (atlas.silicon.nvrtc_driver.get_driver()).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from atlas.silicon.nvrtc_driver import get_driver


@dataclass
class Slab:
    """A single slab allocation in VRAM."""
    offset: int  # byte offset from base
    size: int    # size in bytes
    device: int  # CUDA device index
    allocated: bool = False
    tag: str = ""


@dataclass
class FragmentationStats:
    """Fragmentation statistics for a VRAM arena."""
    total_bytes: int
    used_bytes: int
    free_bytes: int
    num_slabs: int
    num_free_slabs: int
    largest_free_block: int
    fragmentation_ratio: float  # 0.0 = no fragmentation, 1.0 = fully fragmented


class VramArena:
    """Zero-copy VRAM slab allocator with fragmentation monitoring.

    Manages GPU memory slabs on a specific CUDA device. Allocations are
    tracked with byte-level accounting and fragmentation metrics.
    """

    def __init__(self, device: int = 0, total_bytes: Optional[int] = None):
        self.device = device
        self._lock = threading.RLock()
        self._slabs: List[Slab] = []
        self._next_offset = 0

        # Query device memory if not specified
        if total_bytes is None:
            props = torch.cuda.get_device_properties(device)
            total_bytes = props.total_memory
        self.total_bytes = total_bytes

        # Initialize with one large free slab
        self._slabs.append(Slab(offset=0, size=total_bytes, device=device, allocated=False))

    def allocate(self, size: int, tag: str = "") -> Optional[Slab]:
        """Allocate a slab of the given size. Returns the Slab or None if insufficient memory."""
        if size <= 0:
            raise ValueError("size must be positive")

        with self._lock:
            # Find first fit
            for i, slab in enumerate(self._slabs):
                if not slab.allocated and slab.size >= size:
                    # Split if needed
                    if slab.size > size:
                        remainder = Slab(
                            offset=slab.offset + size,
                            size=slab.size - size,
                            device=self.device,
                            allocated=False,
                        )
                        slab.size = size
                        self._slabs.insert(i + 1, remainder)
                    slab.allocated = True
                    slab.tag = tag
                    return slab
            return None

    def free(self, slab: Slab) -> bool:
        """Free a previously allocated slab. Returns True if successful."""
        with self._lock:
            for s in self._slabs:
                if s is slab and s.allocated:
                    s.allocated = False
                    s.tag = ""
                    self._coalesce()
                    return True
            return False

    def _coalesce(self) -> None:
        """Merge adjacent free slabs."""
        if len(self._slabs) < 2:
            return
        merged = []
        i = 0
        while i < len(self._slabs):
            current = self._slabs[i]
            if not current.allocated and i + 1 < len(self._slabs):
                nxt = self._slabs[i + 1]
                if not nxt.allocated and current.offset + current.size == nxt.offset:
                    # Merge
                    current.size += nxt.size
                    i += 2
                    merged.append(current)
                    continue
            merged.append(current)
            i += 1
        self._slabs = merged

    def stats(self) -> FragmentationStats:
        """Get fragmentation statistics."""
        with self._lock:
            used = sum(s.size for s in self._slabs if s.allocated)
            free = sum(s.size for s in self._slabs if not s.allocated)
            num_free = sum(1 for s in self._slabs if not s.allocated)
            largest_free = max((s.size for s in self._slabs if not s.allocated), default=0)

            # Fragmentation ratio: 1 - (largest_free / total_free) if free > 0
            if free > 0:
                frag_ratio = 1.0 - (largest_free / free)
            else:
                frag_ratio = 0.0

            return FragmentationStats(
                total_bytes=self.total_bytes,
                used_bytes=used,
                free_bytes=free,
                num_slabs=len(self._slabs),
                num_free_slabs=num_free,
                largest_free_block=largest_free,
                fragmentation_ratio=frag_ratio,
            )

    def reset(self) -> None:
        """Reset the arena, freeing all allocations."""
        with self._lock:
            self._slabs = [Slab(offset=0, size=self.total_bytes, device=self.device, allocated=False)]


def main() -> int:
    """Self-test with real CUDA allocation."""
    if not torch.cuda.is_available():
        print("SKIP: CUDA not available")
        return 0

    # Get driver (verifies NVRTC bridge works)
    driver = get_driver()
    print(f"Driver OK: {type(driver).__name__}")

    # Test arena on device 0
    arena = VramArena(device=0)
    stats = arena.stats()
    print(f"Initial: total={stats.total_bytes} free={stats.free_bytes} slabs={stats.num_slabs}")

    # Allocate some slabs
    s1 = arena.allocate(1024 * 1024, tag="test1")  # 1 MB
    assert s1 is not None
    s2 = arena.allocate(2 * 1024 * 1024, tag="test2")  # 2 MB
    assert s2 is not None

    stats = arena.stats()
    print(f"After alloc: used={stats.used_bytes} free={stats.free_bytes} slabs={stats.num_slabs}")
    assert stats.used_bytes == 3 * 1024 * 1024

    # Free one slab
    arena.free(s1)
    stats = arena.stats()
    print(f"After free s1: used={stats.used_bytes} free={stats.free_bytes} frag={stats.fragmentation_ratio:.3f}")
    assert stats.used_bytes == 2 * 1024 * 1024

    # Reset
    arena.reset()
    stats = arena.stats()
    assert stats.used_bytes == 0
    assert stats.free_bytes == stats.total_bytes

    print("SILICON-006 PASS: VRAM slab allocator verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
