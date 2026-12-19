"""GGUF Q4_K block unpacker and scale/min extractor.

A Q4_K super-block holds 256 weights in 144 bytes:

    bytes   0..2    d     fp16 super-block scale
    bytes   2..4    dmin  fp16 super-block minimum scale
    bytes   4..16   scales 12 bytes = eight 6-bit scales and eight 6-bit mins
    bytes  16..144  qs    128 bytes = 256 4-bit quants

The 256 weights form eight 32-weight sub-blocks. Sub-block j has scale sc_j and
min m_j, and each weight dequantises as  y = d * sc_j * q - dmin * m_j  with
q in 0..15. The packing of sc/m into the 12 scale bytes follows ggml's
get_scale_min_k4 layout.

Deliverable: whisper_atlas/atlas/native/gguf/q4k_unpack.py
"""
from __future__ import annotations

import sys

import numpy as np

BLOCK_BYTES = 144
BLOCK_WEIGHTS = 256
SUBBLOCKS = 8
GGML_TYPE_Q4_K = 12


def get_scale_min(j: int, scales: np.ndarray) -> tuple[int, int]:
    """Return (scale, min) for sub-block j (0..7) from the 12 packed scale bytes."""
    if not 0 <= j < SUBBLOCKS:
        raise ValueError("sub-block index must be in 0..7")
    q = scales
    if j < 4:
        sc = int(q[j]) & 63
        m = int(q[j + 4]) & 63
    else:
        sc = (int(q[j + 4]) & 0xF) | ((int(q[j - 4]) >> 6) << 4)
        m = (int(q[j + 4]) >> 4) | ((int(q[j]) >> 6) << 4)
    return sc, m


def extract_scale_min(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Return (scales, mins) arrays of length 8 for one Q4_K block."""
    _check_block(raw, 1)
    packed = np.frombuffer(raw, dtype=np.uint8, count=12, offset=4)
    scs = np.zeros(SUBBLOCKS, dtype=np.int32)
    mns = np.zeros(SUBBLOCKS, dtype=np.int32)
    for j in range(SUBBLOCKS):
        scs[j], mns[j] = get_scale_min(j, packed)
    return scs, mns


def _check_block(raw: bytes, n_blocks: int) -> None:
    need = n_blocks * BLOCK_BYTES
    if len(raw) < need:
        raise ValueError(f"need {need} bytes for {n_blocks} Q4_K blocks, got {len(raw)}")


def unpack_q4k(raw: bytes, n_blocks: int) -> np.ndarray:
    """Dequantise `n_blocks` Q4_K super-blocks to a flat float32 array."""
    if n_blocks < 0:
        raise ValueError("n_blocks must be non-negative")
    _check_block(raw, n_blocks)
    out = np.empty(n_blocks * BLOCK_WEIGHTS, dtype=np.float32)
    for b in range(n_blocks):
        blk = raw[b * BLOCK_BYTES:(b + 1) * BLOCK_BYTES]
        d = float(np.frombuffer(blk, dtype="<f2", count=1, offset=0)[0])
        dmin = float(np.frombuffer(blk, dtype="<f2", count=1, offset=2)[0])
        scs, mns = extract_scale_min(blk)
        qs = np.frombuffer(blk, dtype=np.uint8, count=128, offset=16)
        base = b * BLOCK_WEIGHTS
        for g in range(4):  # 64 weights per group, two sub-blocks sharing 32 bytes
            chunk = qs[g * 32:(g + 1) * 32]
            lo = chunk & 0xF
            hi = chunk >> 4
            j_lo, j_hi = 2 * g, 2 * g + 1
            seg_lo = d * scs[j_lo] * lo.astype(np.float32) - dmin * mns[j_lo]
            seg_hi = d * scs[j_hi] * hi.astype(np.float32) - dmin * mns[j_hi]
            out[base + g * 64: base + g * 64 + 32] = seg_lo
            out[base + g * 64 + 32: base + g * 64 + 64] = seg_hi
    return out


def main() -> int:
    """Self-check: one block with known scales, mins and nibbles."""
    scales = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int32)
    mins = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int32)
    raw = _pack_block(1.0, 0.5, scales, mins, np.arange(256) % 16)
    scs, mns = extract_scale_min(raw)
    assert np.array_equal(scs, scales) and np.array_equal(mns, mins)
    out = unpack_q4k(raw, 1)
    # Sub-block layout inside qs: group g holds sub-blocks 2g (low nibble) and 2g+1 (high)
    expected = _expected_from_layout(1.0, 0.5, scales, mins, np.arange(256) % 16)
    assert np.allclose(out, expected)
    print("Q4K_UNPACK_SELFTEST: PASS")
    return 0


def _expected_from_layout(d, dmin, scales, mins, nibbles):
    """Reference dequant written independently of unpack_q4k's loop."""
    out = np.zeros(256, dtype=np.float32)
    for pos in range(256):
        g, within = divmod(pos, 64)
        sub = 2 * g + (within // 32)
        out[pos] = d * scales[sub] * nibbles[pos] - dmin * mins[sub]
    return out


def _pack_block(d: float, dmin: float, scales, mins, nibbles) -> bytes:
    """Encode one Q4_K block. Inverse of get_scale_min / unpack_q4k (used by tests)."""
    scales = [int(x) & 63 for x in scales]
    mins = [int(x) & 63 for x in mins]
    q = [0] * 12
    for j in range(4):
        q[j] = scales[j] | ((scales[j + 4] >> 4) << 6)
        q[j + 4] = mins[j] | ((mins[j + 4] >> 4) << 6)
    for j in range(4, 8):
        q[j + 4] = (scales[j] & 0xF) | ((mins[j] & 0xF) << 4)
    qs = bytearray(128)
    nib = [int(x) & 0xF for x in nibbles]
    for g in range(4):
        for i in range(32):
            lo = nib[g * 64 + i]
            hi = nib[g * 64 + 32 + i]
            qs[g * 32 + i] = lo | (hi << 4)
    head = np.array([d, dmin], dtype="<f2").tobytes()
    return head + bytes(q) + bytes(qs)


if __name__ == "__main__":
    sys.exit(main())
