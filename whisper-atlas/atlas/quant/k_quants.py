"""Vectorized dequantizers for GGML Q5_0, Q5_1, Q8_0 and the K-quants (ATLAS-319).

Turns raw GGUF block bytes into float32 weights for Q8_0, Q5_0, Q5_1, Q2_K,
Q3_K, Q4_K, Q5_K and Q6_K, with no Python loop over elements: every block of a
tensor is decoded at once with NumPy (``backend="torch"`` returns the same
numbers as a ``torch.Tensor``).

Bit-for-bit means *the same float32 results as ggml's C reference*
(``dequantize_row_*`` in ggml-quants.c), so each formula keeps the C
association order and every intermediate is a separate float32 operation:

    Q4_K/Q5_K   (d * sc) * q - (dmin * m)       Q6_K   (d * sc) * q
    Q2_K        (d * (sc & 15)) * q - (dmin * (sc >> 4))
    Q3_K        (d * (sc - 32)) * q             Q8_0   q * d
    Q5_0        (q - 16) * d                    Q5_1   q * d + m

"Unfused" matters: a compiler may contract ``a * b - c`` into one FMA, which
rounds once instead of twice. This module (like ggml's portable C path)
rounds after every operation.

Block layouts (QK_K = 256 values per K-quant super-block, little endian)::

    Q8_0  34 B / 32   f16 d | int8 qs[32]
    Q5_0  22 B / 32   f16 d | u32 qh | u8 qs[16]
    Q5_1  24 B / 32   f16 d | f16 m | u32 qh | u8 qs[16]
    Q2_K  84 B / 256  u8 scales[16] | u8 qs[64] | f16 d | f16 dmin
    Q3_K 110 B / 256  u8 hmask[32] | u8 qs[64] | u8 scales[12] | f16 d
    Q4_K 144 B / 256  f16 d | f16 dmin | u8 scales[12] | u8 qs[128]
    Q5_K 176 B / 256  f16 d | f16 dmin | u8 scales[12] | u8 qh[32] | u8 qs[128]
    Q6_K 210 B / 256  u8 ql[128] | u8 qh[64] | i8 scales[16] | f16 d

Data in is raw bytes (``bytes``, ``bytearray``, ``memoryview`` or a ``uint8``
array) whose length is a whole number of blocks; a partial block is an error,
never silently dropped.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, Union

import numpy as np

QK_K = 256
F32 = np.float32


class QuantError(ValueError):
    """Unknown quant type, or data that is not a whole number of blocks."""


# --- helpers ------------------------------------------------------------------

def _f16(blocks: np.ndarray, offset: int) -> np.ndarray:
    """Per-block little-endian float16 at byte ``offset`` -> float32 [n]."""
    raw = np.ascontiguousarray(blocks[:, offset:offset + 2])
    return raw.view("<f2")[:, 0].astype(F32)


def _u32(blocks: np.ndarray, offset: int) -> np.ndarray:
    raw = np.ascontiguousarray(blocks[:, offset:offset + 4])
    return raw.view("<u4")[:, 0].astype(np.uint32)


def _scale_min_k4(scales: np.ndarray) -> tuple:
    """ggml ``get_scale_min_k4`` for all 8 sub-blocks: uint8 [n,8] scales and mins."""
    n = scales.shape[0]
    sc = np.empty((n, 8), dtype=np.uint8)
    mn = np.empty((n, 8), dtype=np.uint8)
    for j in range(4):
        sc[:, j] = scales[:, j] & 63
        mn[:, j] = scales[:, j + 4] & 63
    for j in range(4, 8):
        sc[:, j] = (scales[:, j + 4] & 0xF) | ((scales[:, j - 4] >> 6) << 4)
        mn[:, j] = (scales[:, j + 4] >> 4) | ((scales[:, j] >> 6) << 4)
    return sc, mn


# --- the dequantizers (blocks: uint8 [n, block_bytes] -> float32 [n, block_elems]) ---

def _q8_0(blocks: np.ndarray) -> np.ndarray:
    d = _f16(blocks, 0)
    qs = np.ascontiguousarray(blocks[:, 2:34]).view(np.int8)
    return qs.astype(F32) * d[:, None]


def _q5_split(blocks: np.ndarray, qs_offset: int) -> tuple:
    """Shared Q5_0/Q5_1 bit unpack: the two 5-bit value halves as int32 [n,16]."""
    qh = _u32(blocks, qs_offset - 4)[:, None]
    qs = blocks[:, qs_offset:qs_offset + 16].astype(np.uint32)
    j = np.arange(16, dtype=np.uint32)[None, :]
    xh0 = ((qh >> j) << np.uint32(4)) & np.uint32(0x10)
    xh1 = (qh >> (j + np.uint32(12))) & np.uint32(0x10)
    return ((qs & 0xF) | xh0).astype(np.int32), ((qs >> 4) | xh1).astype(np.int32)


def _q5_0(blocks: np.ndarray) -> np.ndarray:
    d = _f16(blocks, 0)[:, None]
    lo, hi = _q5_split(blocks, 6)
    return np.concatenate([(lo - 16).astype(F32) * d, (hi - 16).astype(F32) * d], axis=1)


def _q5_1(blocks: np.ndarray) -> np.ndarray:
    d, m = _f16(blocks, 0)[:, None], _f16(blocks, 2)[:, None]
    lo, hi = _q5_split(blocks, 8)
    return np.concatenate([lo.astype(F32) * d + m, hi.astype(F32) * d + m], axis=1)


def _q2_k(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    scales = blocks[:, 0:16].reshape(n, 2, 4, 2)  # index = half*8 + j*2 + sub
    qs = blocks[:, 16:80].reshape(n, 2, 32)
    d, dmin = _f16(blocks, 80), _f16(blocks, 82)
    shift = (2 * np.arange(4, dtype=np.uint8))[None, None, :, None]
    q = ((qs[:, :, None, :] >> shift) & 3).reshape(n, 2, 4, 2, 16)
    dl = d[:, None, None, None] * (scales & 0xF).astype(F32)
    ml = dmin[:, None, None, None] * (scales >> 4).astype(F32)
    return (dl[..., None] * q.astype(F32) - ml[..., None]).reshape(n, QK_K)


def _q3_k(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    hm = blocks[:, 0:32]
    qs = blocks[:, 32:96].reshape(n, 2, 32)
    d_all = _f16(blocks, 108)
    aux = np.ascontiguousarray(blocks[:, 96:108]).view("<u4")  # [n,3]
    k1, k2 = np.uint32(0x03030303), np.uint32(0x0F0F0F0F)
    a0, a1, tmp = aux[:, 0], aux[:, 1], aux[:, 2]
    unpacked = np.stack([
        (a0 & k2) | (((tmp >> np.uint32(0)) & k1) << np.uint32(4)),
        (a1 & k2) | (((tmp >> np.uint32(2)) & k1) << np.uint32(4)),
        ((a0 >> np.uint32(4)) & k2) | (((tmp >> np.uint32(4)) & k1) << np.uint32(4)),
        ((a1 >> np.uint32(4)) & k2) | (((tmp >> np.uint32(6)) & k1) << np.uint32(4)),
    ], axis=1).astype("<u4")
    scales = unpacked.view(np.int8).reshape(n, 2, 4, 2).astype(np.int32) - 32
    shift = (2 * np.arange(4, dtype=np.uint8))[None, None, :, None]
    q = ((qs[:, :, None, :] >> shift) & 3).astype(np.int32)  # [n,2,4,32]
    bit = (4 * np.arange(2)[:, None] + np.arange(4)[None, :]).astype(np.uint8)  # mask bit per (half, j)
    high = (hm[:, None, None, :] >> bit[None, :, :, None]) & 1
    val = (q - 4 * (1 - high.astype(np.int32))).reshape(n, 2, 4, 2, 16)
    dl = d_all[:, None, None, None] * scales.astype(F32)
    return (dl[..., None] * val.astype(F32)).reshape(n, QK_K)


def _k4_scales(blocks: np.ndarray) -> tuple:
    d, dmin = _f16(blocks, 0), _f16(blocks, 2)
    sc, mn = _scale_min_k4(blocks[:, 4:16])
    dd = d[:, None] * sc.astype(F32)    # d1/d2 of the C code, 8 per block
    mm = dmin[:, None] * mn.astype(F32)  # m1/m2
    return dd, mm


def _q4_k(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    dd, mm = _k4_scales(blocks)
    qs = blocks[:, 16:144].reshape(n, 4, 32)
    lo = dd[:, 0::2, None] * (qs & 0xF).astype(F32) - mm[:, 0::2, None]
    hi = dd[:, 1::2, None] * (qs >> 4).astype(F32) - mm[:, 1::2, None]
    return np.stack([lo, hi], axis=2).reshape(n, QK_K)


def _q5_k(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    dd, mm = _k4_scales(blocks)
    qh = blocks[:, 16:48][:, None, :]                      # [n,1,32]
    qs = blocks[:, 48:176].reshape(n, 4, 32)
    g = np.arange(4, dtype=np.uint8)[None, :, None]
    h1 = ((qh >> (2 * g)) & 1).astype(np.int32) * 16        # u1 = 1 << 2g
    h2 = ((qh >> (2 * g + 1)) & 1).astype(np.int32) * 16    # u2 = 2 << 2g
    lo = dd[:, 0::2, None] * ((qs & 0xF).astype(np.int32) + h1).astype(F32) - mm[:, 0::2, None]
    hi = dd[:, 1::2, None] * ((qs >> 4).astype(np.int32) + h2).astype(F32) - mm[:, 1::2, None]
    return np.stack([lo, hi], axis=2).reshape(n, QK_K)


def _q6_k(blocks: np.ndarray) -> np.ndarray:
    n = blocks.shape[0]
    ql = blocks[:, 0:128].reshape(n, 2, 64).astype(np.int32)
    qh = blocks[:, 128:192].reshape(n, 2, 32).astype(np.int32)
    sc = np.ascontiguousarray(blocks[:, 192:208]).view(np.int8).reshape(n, 2, 4, 2).astype(F32)
    d = _f16(blocks, 208)
    a, b = ql[:, :, 0:32], ql[:, :, 32:64]
    q = np.stack([
        ((a & 0xF) | (((qh >> 0) & 3) << 4)) - 32,
        ((b & 0xF) | (((qh >> 2) & 3) << 4)) - 32,
        ((a >> 4) | (((qh >> 4) & 3) << 4)) - 32,
        ((b >> 4) | (((qh >> 6) & 3) << 4)) - 32,
    ], axis=2).reshape(n, 2, 4, 2, 16)
    scaled = d[:, None, None, None, None] * sc[..., None]   # (d * sc) first, as in C
    return (scaled * q.astype(F32)).reshape(n, QK_K)


# --- registry and public API ----------------------------------------------------

@dataclass(frozen=True)
class QuantSpec:
    name: str
    ggml_id: int
    block_elems: int
    block_bytes: int
    fn: Callable[[np.ndarray], np.ndarray]


SPECS: Dict[str, QuantSpec] = {s.name: s for s in (
    QuantSpec("Q5_0", 6, 32, 22, _q5_0),
    QuantSpec("Q5_1", 7, 32, 24, _q5_1),
    QuantSpec("Q8_0", 8, 32, 34, _q8_0),
    QuantSpec("Q2_K", 10, QK_K, 84, _q2_k),
    QuantSpec("Q3_K", 11, QK_K, 110, _q3_k),
    QuantSpec("Q4_K", 12, QK_K, 144, _q4_k),
    QuantSpec("Q5_K", 13, QK_K, 176, _q5_k),
    QuantSpec("Q6_K", 14, QK_K, 210, _q6_k),
)}
_BY_ID = {s.ggml_id: s for s in SPECS.values()}


def quant_spec(qtype: Union[str, int]) -> QuantSpec:
    """Resolve a name (``"q4_k"``) or GGML type id (``12``) to its spec."""
    if isinstance(qtype, bool):
        raise QuantError(f"unsupported quant type {qtype!r}")
    if isinstance(qtype, int):
        if qtype in _BY_ID:
            return _BY_ID[qtype]
    elif isinstance(qtype, str) and qtype.strip().upper() in SPECS:
        return SPECS[qtype.strip().upper()]
    raise QuantError(f"unsupported quant type {qtype!r}; supported: {', '.join(SPECS)}")


def _as_bytes(data: Any) -> np.ndarray:
    if isinstance(data, np.ndarray):
        if data.dtype != np.uint8:
            raise QuantError(f"data array must be uint8, got {data.dtype}")
        return np.ascontiguousarray(data).reshape(-1)
    try:
        return np.frombuffer(data, dtype=np.uint8)
    except TypeError as exc:
        raise QuantError(f"data must be bytes-like or a uint8 array, got {type(data).__name__}") from exc


def dequantize(data: Any, qtype: Union[str, int], *, backend: str = "numpy") -> Any:
    """Dequantize raw block bytes to a flat float32 array (or ``torch.Tensor``)."""
    spec = quant_spec(qtype)
    raw = _as_bytes(data)
    if raw.size % spec.block_bytes:
        raise QuantError(
            f"{spec.name} data is {raw.size} bytes, not a whole number of {spec.block_bytes}-byte blocks")
    blocks = raw.reshape(-1, spec.block_bytes)
    if blocks.shape[0]:
        # NaN/Inf scales propagate exactly as in the C reference; that is intended, not a warning-worthy event
        with np.errstate(invalid="ignore", over="ignore"):
            out = spec.fn(blocks).astype(F32, copy=False).reshape(-1)
    else:
        out = np.empty(0, dtype=F32)
    if backend == "numpy":
        return out
    if backend == "torch":
        import torch

        return torch.from_numpy(np.ascontiguousarray(out))
    raise QuantError(f"unknown backend {backend!r}; use 'numpy' or 'torch'")


def n_blocks(nbytes: int, qtype: Union[str, int]) -> int:
    spec = quant_spec(qtype)
    if nbytes % spec.block_bytes:
        raise QuantError(f"{nbytes} bytes is not a whole number of {spec.name} blocks")
    return nbytes // spec.block_bytes


def main() -> int:
    """Self-check: sizes, zero blocks, and one hand-computed Q8_0 block."""
    checks = []
    checks.append(("every spec decodes a zero block to zeros",
                   all(not dequantize(bytes(s.block_bytes), s.name).any()
                       and dequantize(bytes(s.block_bytes), s.name).size == s.block_elems for s in SPECS.values())))
    block = np.float16(0.5).tobytes() + bytes(np.arange(-16, 16, dtype=np.int8).tobytes())
    checks.append(("Q8_0 d=0.5, q=-16..15 -> q/2",
                   dequantize(block, "q8_0").tolist() == [q / 2 for q in range(-16, 16)]))
    try:
        dequantize(bytes(10), "Q4_K")
        checks.append(("partial block is rejected", False))
    except QuantError:
        checks.append(("partial block is rejected", True))
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if not all(ok for _, ok in checks):
        print("ATLAS319_K_QUANTS_FAIL")
        return 1
    print(f"ATLAS319_K_QUANTS_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
