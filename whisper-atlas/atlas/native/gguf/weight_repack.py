"""Weight Repacking Optimizer for Coalesced GPU Memory Reads (ATLAS3-027-R2).
Interleaves row-major GGUF quantized blocks into warp-coalesced tiles so
adjacent threads in a 32-lane warp read contiguous 128-byte cache lines.
"""
from typing import Tuple


def repack_blocks_for_warp(
    weights_bytes: bytes,
    rows: int,
    blocks_per_row: int,
    block_bytes: int,
    tile_rows: int = 32,
) -> Tuple[bytes, dict]:
    expected = rows * blocks_per_row * block_bytes
    if len(weights_bytes) != expected:
        raise ValueError(f"Expected {expected} bytes, got {len(weights_bytes)}")
    if tile_rows <= 0:
        raise ValueError("tile_rows must be positive")

    padded_rows = ((rows + tile_rows - 1) // tile_rows) * tile_rows
    out = bytearray(padded_rows * blocks_per_row * block_bytes)

    for tile_start in range(0, padded_rows, tile_rows):
        tile_idx = tile_start // tile_rows
        tile_base = tile_idx * tile_rows * blocks_per_row * block_bytes
        for b in range(blocks_per_row):
            for r_off in range(tile_rows):
                r = tile_start + r_off
                if r >= rows:
                    continue
                src_off = (r * blocks_per_row + b) * block_bytes
                dst_off = tile_base + (b * tile_rows + r_off) * block_bytes
                out[dst_off : dst_off + block_bytes] = weights_bytes[src_off : src_off + block_bytes]

    meta = {
        "rows": rows,
        "padded_rows": padded_rows,
        "blocks_per_row": blocks_per_row,
        "block_bytes": block_bytes,
        "tile_rows": tile_rows,
    }
    return bytes(out), meta


def unpack_blocks_from_warp(repacked_bytes: bytes, meta: dict) -> bytes:
    rows = meta["rows"]
    padded_rows = meta["padded_rows"]
    blocks_per_row = meta["blocks_per_row"]
    block_bytes = meta["block_bytes"]
    tile_rows = meta["tile_rows"]

    out = bytearray(rows * blocks_per_row * block_bytes)
    for tile_start in range(0, padded_rows, tile_rows):
        tile_idx = tile_start // tile_rows
        tile_base = tile_idx * tile_rows * blocks_per_row * block_bytes
        for b in range(blocks_per_row):
            for r_off in range(tile_rows):
                r = tile_start + r_off
                if r >= rows:
                    continue
                src_off = tile_base + (b * tile_rows + r_off) * block_bytes
                dst_off = (r * blocks_per_row + b) * block_bytes
                out[dst_off : dst_off + block_bytes] = repacked_bytes[src_off : src_off + block_bytes]
    return bytes(out)
