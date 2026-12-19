"""Tests for Weight Repacking Optimizer (ATLAS3-027-R2)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from atlas.native.gguf.weight_repack import repack_blocks_for_warp, unpack_blocks_from_warp


def test_repack_and_unpack_roundtrip():
    rows, blocks_per_row, block_bytes = 5, 3, 18
    raw = bytes((i % 251) for i in range(rows * blocks_per_row * block_bytes))

    repacked, meta = repack_blocks_for_warp(raw, rows, blocks_per_row, block_bytes, tile_rows=4)
    assert meta["padded_rows"] == 8
    assert len(repacked) == 8 * blocks_per_row * block_bytes

    restored = unpack_blocks_from_warp(repacked, meta)
    assert restored == raw, "Round-trip repack/unpack must be lossless"


if __name__ == "__main__":
    test_repack_and_unpack_roundtrip()
    print("ATLAS3-027-R2_PASS: all weight_repack tests passed")
