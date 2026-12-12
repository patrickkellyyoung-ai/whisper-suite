"""Reference Q4_K *encoder* (ATLAS-383 support module).

gguf-py can decode Q4_K but cannot encode it, and the ATLAS golden fixtures need
a real Q4_K model. This is a straightforward min/max encoder, NOT llama.cpp's
iterative `make_qkx2_quants` search: it produces valid Q4_K blocks whose decode
error is a little larger than llama.cpp's, which is irrelevant for a golden
fixture because every test compares against the *decoded* weights.

Block layout (144 bytes / 256 weights, identical to GGML):
    d (f16) | dmin (f16) | scales[12] (8 x 6-bit scale + 8 x 6-bit min) | qs[128]
A weight decodes as ``d * sc[s] * q - dmin * m[s]`` with ``q`` in 0..15 and one
(sc, m) pair per 32-weight sub-block ``s``. Within each 64-weight chunk the
first 32 weights are the low nibbles of 32 bytes and the next 32 the high ones.
"""
from __future__ import annotations

import numpy as np

QK_K = 256
BLOCK_BYTES = 144


class Q4KEncodeError(ValueError):
    pass


def pack_scales(sc: np.ndarray, mn: np.ndarray) -> np.ndarray:
    """Pack 8 six-bit scales + 8 six-bit mins into 12 bytes (inverse of get_scale_min_k4)."""
    sc = np.asarray(sc, dtype=np.uint8)
    mn = np.asarray(mn, dtype=np.uint8)
    q = np.zeros(12, dtype=np.uint8)
    for j in range(4):
        q[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6)
        q[j + 4] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6)
        q[j + 8] = (sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4)
    return q


def quantize_q4_k(w: np.ndarray) -> np.ndarray:
    """Quantize float weights ``[rows, k]`` (k a multiple of 256) to packed Q4_K bytes.

    Returns a flat ``uint8`` array of ``rows * k/256 * 144`` bytes in row-major block order.
    """
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2 or w.shape[1] % QK_K != 0 or w.shape[1] == 0:
        raise Q4KEncodeError(f"need a 2-D array whose row length is a multiple of {QK_K}, got {w.shape}")
    if not np.isfinite(w).all():
        raise Q4KEncodeError("weights must be finite")
    x = w.reshape(-1, 8, 32)  # [blocks, sub-block, 32]
    lo = np.minimum(x.min(axis=2), 0.0)  # offsets are -dmin*m with m >= 0, so the floor must be <= 0
    hi = np.maximum(x.max(axis=2), lo + 1e-12)
    scale = (hi - lo) / 15.0  # per sub-block
    minv = -lo  # >= 0
    d = np.maximum(scale.max(axis=1), 1e-30) / 63.0
    dmin = np.maximum(minv.max(axis=1), 1e-30) / 63.0
    # f16 round-trip so encoder arithmetic uses exactly what the decoder will see
    d16 = d.astype(np.float16)
    dmin16 = dmin.astype(np.float16)
    df = d16.astype(np.float32)[:, None]
    dminf = dmin16.astype(np.float32)[:, None]
    # f16 underflow can make d/dmin exactly 0 (all-zero blocks): decode is then 0 whatever the codes are
    sc = np.clip(np.rint(scale / np.where(df == 0, 1.0, df)), 0, 63).astype(np.uint8)
    mn = np.clip(np.rint(minv / np.where(dminf == 0, 1.0, dminf)), 0, 63).astype(np.uint8)
    sc = np.where(df == 0, 0, sc).astype(np.uint8)
    mn = np.where(dminf == 0, 0, mn).astype(np.uint8)
    step = df * sc.astype(np.float32)  # [blocks, 8]
    off = dminf * mn.astype(np.float32)
    safe = np.where(step == 0, 1.0, step)
    q = np.clip(np.rint((x + off[:, :, None]) / safe[:, :, None]), 0, 15).astype(np.uint8)
    q = np.where((step == 0)[:, :, None], 0, q)  # a zero scale decodes to zero regardless of q

    n = x.shape[0]
    out = np.zeros((n, BLOCK_BYTES), dtype=np.uint8)
    out[:, 0:2] = d16.reshape(-1, 1).view(np.uint8)
    out[:, 2:4] = dmin16.reshape(-1, 1).view(np.uint8)
    for b in range(n):
        out[b, 4:16] = pack_scales(sc[b], mn[b])
    qc = q.reshape(n, 4, 2, 32)  # [block, 64-chunk, (lo|hi) sub-block, lane]
    out[:, 16:144] = (qc[:, :, 0, :] | (qc[:, :, 1, :] << 4)).reshape(n, 128)
    return out.reshape(-1)


def main() -> int:
    rng = np.random.default_rng(0)
    w = rng.normal(0, 0.05, size=(4, 512)).astype(np.float32)
    packed = quantize_q4_k(w)
    assert packed.size == 4 * 2 * BLOCK_BYTES
    print(f"ATLAS_383_Q4K_ENCODE_OK bytes={packed.size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
