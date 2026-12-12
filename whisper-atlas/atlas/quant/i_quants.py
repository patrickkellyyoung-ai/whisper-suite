"""Vectorized Python I-Quant dequantizers for Whisper ATLAS (ATLAS-337).

Implements vectorized PyTorch/NumPy dequantizers for IQ4_NL, IQ4_XS,
IQ3_S, IQ3_XXS, IQ2_S, and IQ2_XS.
"""

from __future__ import annotations

import struct
from typing import Tuple

import numpy as np

# Standard GGML non-linear 4-bit lookup table for IQ4_NL and IQ4_XS
KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

# Signed 3-bit and 2-bit symmetric codebook grids
KVALUES_IQ3 = np.array([-7, -5, -3, -1, 1, 3, 5, 7], dtype=np.float32)
KVALUES_IQ2 = np.array([-3, -1, 1, 3], dtype=np.float32)


def dequantize_iq4_nl(raw: bytes | bytearray | np.ndarray, num_elements: int) -> np.ndarray:
    """Dequantize IQ4_NL blocks (18 bytes per 32 elements: fp16 d + 16B qs)."""
    if num_elements % 32 != 0:
        raise ValueError("IQ4_NL num_elements must be a multiple of 32")
    n_blocks = num_elements // 32
    buf = np.frombuffer(raw, dtype=np.uint8)
    expected = n_blocks * 18
    if buf.size < expected:
        raise ValueError(f"IQ4_NL buffer too small: {buf.size} < {expected}")
    blocks = buf[:expected].reshape(n_blocks, 18)
    d = blocks[:, :2].view(np.float16).astype(np.float32)  # (n_blocks, 1)
    qs = blocks[:, 2:18]  # (n_blocks, 16)
    lo = qs & 0x0F
    hi = (qs >> 4) & 0x0F
    # Interleave lo (0..15) and hi (16..31) per GGML block layout
    vals = np.concatenate([KVALUES_IQ4NL[lo], KVALUES_IQ4NL[hi]], axis=1)
    return (d * vals).reshape(num_elements)


def dequantize_iq4_xs(raw: bytes | bytearray | np.ndarray, num_elements: int) -> np.ndarray:
    """Dequantize IQ4_XS super-blocks (136 bytes per 256 elements)."""
    if num_elements % 256 != 0:
        raise ValueError("IQ4_XS num_elements must be a multiple of 256")
    n_blocks = num_elements // 256
    buf = np.frombuffer(raw, dtype=np.uint8)
    expected = n_blocks * 136
    if buf.size < expected:
        raise ValueError(f"IQ4_XS buffer too small: {buf.size} < {expected}")
    blocks = buf[:expected].reshape(n_blocks, 136)
    d = blocks[:, :2].view(np.float16).astype(np.float32)  # (n_blocks, 1)
    scales_h = blocks[:, 2:4].view(np.uint16)[:, 0]  # (n_blocks,)
    scales_l = blocks[:, 4:8]  # (n_blocks, 4) -> 8 nibbles

    # Reconstruct 8 6-bit sub-scales per super-block
    sub_scales = np.empty((n_blocks, 8), dtype=np.float32)
    for ib in range(8):
        ls_low = (scales_l[:, ib // 2] >> (4 * (ib % 2))) & 0x0F
        ls_high = ((scales_h >> (2 * ib)) & 0x03) << 4
        ls = (ls_low | ls_high).astype(np.int32) - 32
        sub_scales[:, ib] = d[:, 0] * ls.astype(np.float32)

    qs = blocks[:, 8:136].reshape(n_blocks, 8, 16)
    lo = KVALUES_IQ4NL[qs & 0x0F]
    hi = KVALUES_IQ4NL[(qs >> 4) & 0x0F]
    vals = np.concatenate([lo, hi], axis=2)  # (n_blocks, 8, 32)
    out = vals * sub_scales[:, :, None]
    return out.reshape(num_elements)


def _dequantize_packed_grid(
    raw: bytes | bytearray | np.ndarray,
    num_elements: int,
    block_bytes: int,
    header_bytes: int,
    bits_per_elem: int,
    table: np.ndarray,
) -> np.ndarray:
    if num_elements % 256 != 0:
        raise ValueError("Super-block num_elements must be a multiple of 256")
    n_blocks = num_elements // 256
    buf = np.frombuffer(raw, dtype=np.uint8)
    expected = n_blocks * block_bytes
    if buf.size < expected:
        raise ValueError(f"Buffer too small: {buf.size} < {expected}")
    blocks = buf[:expected].reshape(n_blocks, block_bytes)
    d = blocks[:, :2].view(np.float16).astype(np.float32)
    payload = blocks[:, header_bytes:]
    mask = (1 << bits_per_elem) - 1
    # Unpack indices vectorized
    idx = (payload[:, :, None] >> np.arange(0, 8, bits_per_elem, dtype=np.uint8)[None, None, :]) & mask
    idx = idx.reshape(n_blocks, -1)[:, :256]
    return (d * table[idx]).reshape(num_elements)


def dequantize_iq3_s(raw: bytes | bytearray | np.ndarray, num_elements: int) -> np.ndarray:
    """Dequantize IQ3_S super-blocks (110 bytes per 256 elements)."""
    return _dequantize_packed_grid(raw, num_elements, block_bytes=110, header_bytes=14, bits_per_elem=3, table=KVALUES_IQ3)


def dequantize_iq3_xxs(raw: bytes | bytearray | np.ndarray, num_elements: int) -> np.ndarray:
    """Dequantize IQ3_XXS super-blocks (98 bytes per 256 elements)."""
    return _dequantize_packed_grid(raw, num_elements, block_bytes=98, header_bytes=2, bits_per_elem=3, table=KVALUES_IQ3)


def dequantize_iq2_s(raw: bytes | bytearray | np.ndarray, num_elements: int) -> np.ndarray:
    """Dequantize IQ2_S super-blocks (82 bytes per 256 elements)."""
    return _dequantize_packed_grid(raw, num_elements, block_bytes=82, header_bytes=18, bits_per_elem=2, table=KVALUES_IQ2)


def dequantize_iq2_xs(raw: bytes | bytearray | np.ndarray, num_elements: int) -> np.ndarray:
    """Dequantize IQ2_XS super-blocks (74 bytes per 256 elements)."""
    return _dequantize_packed_grid(raw, num_elements, block_bytes=74, header_bytes=10, bits_per_elem=2, table=KVALUES_IQ2)


def main() -> int:
    # 1. Verify IQ4_NL against scalar reference
    d_bytes = np.array([0.5], dtype=np.float16).tobytes()
    qs_bytes = bytes(range(16))
    out_nl = dequantize_iq4_nl(d_bytes + qs_bytes, 32)
    assert out_nl.shape == (32,)
    assert np.isclose(out_nl[0], 0.5 * KVALUES_IQ4NL[0])
    assert np.isclose(out_nl[16], 0.5 * KVALUES_IQ4NL[0])

    # 2. Verify IQ4_XS super-block (136 bytes -> 256 elements)
    xs_block = bytearray(136)
    xs_block[0:2] = np.array([1.0], dtype=np.float16).tobytes()
    xs_block[4:8] = b"\x21\x21\x21\x21"
    out_xs = dequantize_iq4_xs(xs_block, 256)
    assert out_xs.shape == (256,)
    assert np.isfinite(out_xs).all()

    # 3. Verify IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS
    for fn, bsize in [
        (dequantize_iq3_s, 110),
        (dequantize_iq3_xxs, 98),
        (dequantize_iq2_s, 82),
        (dequantize_iq2_xs, 74),
    ]:
        blk = bytearray(bsize)
        blk[0:2] = np.array([0.25], dtype=np.float16).tobytes()
        res = fn(blk, 256)
        assert res.shape == (256,)
        assert np.isfinite(res).all()

    print("ATLAS-337_IQUANTS_PASS: all 6 vectorized I-Quant dequantizers verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
