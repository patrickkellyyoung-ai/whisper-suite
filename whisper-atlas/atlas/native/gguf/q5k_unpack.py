"""GGUF Q5_K block unpacker and high-bit reconstructor (APEX2 ATLAS3-006-R2).

Layout of one ggml ``block_q5_K`` (QK_K = 256 weights, 176 bytes):

    d      fp16      super-block scale           (bytes   0..1)
    dmin   fp16      super-block minimum scale   (bytes   2..3)
    scales 12 bytes  eight 6-bit scales and eight 6-bit mins, packed (bytes 4..15)
    qh     32 bytes  the 5th bit of each weight  (bytes 16..47)
    qs     128 bytes the low 4 bits of each weight (bytes 48..175)

Reconstruction, as ggml's dequantize_row_q5_K does it:

    for each of the 4 groups of 64 weights (group g uses scale pair 2g, 2g+1):
        low nibble  n = qs & 0x0F  plus 16 if the group's u1 bit is set in qh
        high nibble n = qs >> 4    plus 16 if the group's u2 bit is set in qh
        value = d_scale * n - d_min

``unpack_q5k`` returns the float weights; ``unpack_q5k_block`` decodes one block
and also exposes the raw 5-bit codes and sub-block scales for kernel work.
Pure Python with ``struct``; no numpy dependency at runtime.
"""

from __future__ import annotations

import struct
from typing import List, NamedTuple, Sequence

QK_K = 256
BLOCK_BYTES = 176
SCALE_BYTES = 12
_HDR = struct.Struct("<ee")  # d, dmin as IEEE half floats


class Q5KError(ValueError):
    """Raised for buffers whose size or header values cannot be a Q5_K stream."""


class Q5KBlock(NamedTuple):
    d: float
    dmin: float
    scales: List[int]     # 8 sub-block scales, 0..63
    mins: List[int]       # 8 sub-block mins, 0..63
    codes: List[int]      # 256 five-bit codes, 0..31


def _scale_min_k4(j: int, q: Sequence[int]):
    """ggml's get_scale_min_k4: unpack the j-th 6-bit (scale, min) pair."""
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    scale = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4)
    minimum = (q[j + 4] >> 4) | ((q[j] >> 6) << 4)
    return scale, minimum


def unpack_q5k_block(block: bytes) -> Q5KBlock:
    if len(block) != BLOCK_BYTES:
        raise Q5KError(f"a Q5_K block is {BLOCK_BYTES} bytes, got {len(block)}")
    d, dmin = _HDR.unpack_from(block, 0)
    for name, v in (("d", d), ("dmin", dmin)):
        if v != v or v in (float("inf"), float("-inf")):
            raise Q5KError(f"non-finite super-block scale {name}")
    scale_bytes = block[4:4 + SCALE_BYTES]
    qh = block[16:48]
    qs = block[48:176]

    scales, mins = [], []
    for j in range(8):
        sc, mn = _scale_min_k4(j, scale_bytes)
        scales.append(sc)
        mins.append(mn)

    codes = [0] * QK_K
    out_idx = 0
    u1, u2 = 1, 2
    for g in range(4):
        ql = qs[g * 32:(g + 1) * 32]
        for l in range(32):
            low = ql[l] & 0x0F
            if qh[l] & u1:
                low += 16
            codes[out_idx + l] = low
        out_idx += 32
        for l in range(32):
            high = ql[l] >> 4
            if qh[l] & u2:
                high += 16
            codes[out_idx + l] = high
        out_idx += 32
        u1 <<= 2
        u2 <<= 2
    return Q5KBlock(float(d), float(dmin), scales, mins, codes)


def dequantize_block(blk: Q5KBlock) -> List[float]:
    out = [0.0] * QK_K
    for sub in range(8):
        scale = blk.d * blk.scales[sub]
        minimum = blk.dmin * blk.mins[sub]
        base = sub * 32
        for i in range(32):
            out[base + i] = scale * blk.codes[base + i] - minimum
    return out


def unpack_q5k(data: bytes, n_elements: int) -> List[float]:
    """Decode a whole Q5_K tensor. ``n_elements`` must be a multiple of 256."""
    if n_elements < 0 or n_elements % QK_K:
        raise Q5KError(f"element count {n_elements} is not a multiple of {QK_K}")
    n_blocks = n_elements // QK_K
    if len(data) != n_blocks * BLOCK_BYTES:
        raise Q5KError(
            f"{n_blocks} blocks need {n_blocks * BLOCK_BYTES} bytes, got {len(data)}"
        )
    out: List[float] = []
    for b in range(n_blocks):
        block = data[b * BLOCK_BYTES:(b + 1) * BLOCK_BYTES]
        out.extend(dequantize_block(unpack_q5k_block(block)))
    return out


def main() -> int:
    # Self-check: a block whose codes are all 0 and mins are all 0 decodes to zeros.
    zero = bytes(BLOCK_BYTES)
    assert unpack_q5k(zero, QK_K) == [0.0] * QK_K
    # A block with d=1.0, scale[0]=1, code 1 in the first weight decodes to 1.0 there.
    blk = bytearray(BLOCK_BYTES)
    struct.pack_into("<ee", blk, 0, 1.0, 0.0)
    blk[4] = 1
    blk[48] = 1
    vals = unpack_q5k(bytes(blk), QK_K)
    assert vals[0] == 1.0 and vals[1] == 0.0, vals[:2]
    print("q5k_unpack self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
