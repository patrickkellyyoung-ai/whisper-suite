"""Lazy on-demand mmap expert loader for MoE sparse routing."""

from __future__ import annotations

import mmap
from typing import Dict, Sequence


class LazyMmapExpertLoader:
    """Loads only top-k selected experts from mmap without materializing inactive experts."""

    def __init__(self, file_path: str, num_experts: int, expert_byte_size: int) -> None:
        self.file_path = file_path
        self.num_experts = num_experts
        self.expert_byte_size = expert_byte_size
        self._file = open(file_path, "rb")
        self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self.bytes_materialized = 0
        self.experts_loaded_count = 0

    def load_experts(self, expert_ids: Sequence[int]) -> Dict[int, bytes]:
        """Materialize only the requested expert IDs from the mmap."""
        loaded: Dict[int, bytes] = {}
        for eid in expert_ids:
            if eid < 0 or eid >= self.num_experts:
                raise IndexError(f"Expert ID {eid} out of range [0, {self.num_experts})")
            if eid in loaded:
                continue
            start = eid * self.expert_byte_size
            end = start + self.expert_byte_size
            loaded[eid] = self._mm[start:end]
            self.bytes_materialized += self.expert_byte_size
            self.experts_loaded_count += 1
        return loaded

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_file", None) is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "LazyMmapExpertLoader":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
