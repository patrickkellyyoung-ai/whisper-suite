"""Tests for ATLAS-366 (atlas/moe/lazy_loader.py)."""

import os
import sys
import tempfile

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")

from atlas.moe.lazy_loader import LazyMmapExpertLoader


def test_lazy_loader_only_materializes_top_k() -> None:
    num_experts = 256
    expert_size = 1024
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "experts.bin")
        with open(path, "wb") as f:
            for eid in range(num_experts):
                f.write(bytes([eid & 0xFF]) * expert_size)

        with LazyMmapExpertLoader(path, num_experts, expert_size) as loader:
            selected = loader.load_experts([7, 199])
            assert len(selected) == 2
            assert selected[7][:4] == b"\x07\x07\x07\x07"
            assert selected[199][:4] == bytes([199]) * 4
            assert loader.experts_loaded_count == 2
            assert loader.bytes_materialized == 2 * expert_size


if __name__ == "__main__":
    test_lazy_loader_only_materializes_top_k()
    print("ATLAS-366 PASS: LazyMmapExpertLoader materialized only 2/256 experts")