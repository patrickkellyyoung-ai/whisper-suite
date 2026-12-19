"""GGUF Q2_K / Q3_K ultra-low-bit dequantizer & parity check (ATLAS3-010-R2).

Block layouts (QK_K = 256 weights per super-block):

``block_q2_K`` (84 bytes)::

    scales  16 bytes  sixteen 4-bit scale/min pairs (low nibble scale, high nibble min)
    qs      64 bytes  two 32-byte groups of 2-bit quants, packed 4 lanes per byte
    d        fp16     super-block scale (offset 80)
    dmin     fp16     super-block min scale (offset 82)

    Weight order per 128-weight half: for shift in 0,2,4,6 -> 16 weights from
    qs[l] & 3, then 16 weights from qs[l+16] & 3.  Each 16-weight run uses one
    scales[] byte: value = d * (scale & 0xF) * q - dmin * (scale >> 4).

``block_q3_K`` (110 bytes)::

    hmask   32 bytes  high bit of each 3-bit quant
    qs      64 bytes  low 2 bits of each quant
    scales  12 bytes  sixteen 6-bit signed scales packed 4 low-nibble + 8 high-2-bit bytes
    d        fp16     super-block scale (offset 108)

    Scale unpack: scales 0..7 from low nibbles of bytes 0..7, scales 8..15 from
    high nibbles of bytes 0..7, and the high 2 bits of scale k come from
    bytes[8 + (k % 4)] >> (2 * (k // 4)); signed value = packed - 32.

    Weight q = (qs >> shift & 3) - (4 if hmask bit is 0 else 0), value = d * scale * q.

Pure Python (``struct`` only), no numpy at runtime.  ``parity_check`` returns a
deterministic SHA-256 over little-endian float32 decoded weights so kernels in
other languages can be compared bit-for-bit.
"""

from __future__ import annotations

import hashlib
import struct
from typing import List, NamedTuple, Sequence, Tuple

QK_K = 256

Q2K_BLOCK_BYTES = 84
Q2K_SCALE_BYTES = 16
Q2K_QS_BYTES = 64
Q2K_HDR_OFFSET = 80

Q3K_BLOCK_BYTES = 110
Q3K_HMASK_BYTES = 32
Q3K_QS_BYTES = 64
Q3K_SCALE_BYTES = 12
Q3K_HDR_OFFSET = 108

_HDR = struct.Struct("<e")


class GGUFUnpackError(ValueError):
    """Raised for buffers that cannot be a Q2_K / Q3_K stream."""


class Q2KBlock(NamedTuple):
    d: float
    dmin: float
    scales: List[int]   # 16 packed bytes: low nibble scale, high nibble min
    quants: List[int]   # 256 two-bit codes, 0..3


class Q3KBlock(NamedTuple):
    d: float
    scales: List[int]   # 16 signed scales, -32..31
    quants: List[int]   # 256 signed codes, -4..3
    high_bits: List[int]  # 256 raw hmask bits, 0/1


class ParityReport(NamedTuple):
    qtype: str
    blocks: int
    elements: int
    checksum: str
    all_finite: bool


def _half_at(data: bytes, offset: int) -> float:
    (value,) = _HDR.unpack_from(data, offset)
    if value != value or value in (float("inf"), float("-inf")):
        raise GGUFUnpackError("non-finite super-block scale")
    return float(value)


def _check_len(data: bytes, block_bytes: int, label: str) -> None:
    if len(data) != block_bytes:
        raise GGUFUnpackError(
            f"a {label} block is {block_bytes} bytes, got {len(data)}")


def unpack_q2k_block(block: bytes) -> Q2KBlock:
    _check_len(block, Q2K_BLOCK_BYTES, "Q2_K")
    d = _half_at(block, Q2K_HDR_OFFSET)
    dmin = _half_at(block, Q2K_HDR_OFFSET + 2)
    scales = list(block[0:Q2K_SCALE_BYTES])
    qs = block[Q2K_SCALE_BYTES:Q2K_SCALE_BYTES + Q2K_QS_BYTES]

    quants = [0] * QK_K
    out = 0
    for half in range(2):
        base = half * 32
        for j in range(4):
            shift = 2 * j
            chunk = qs[base:base + 32]
            for l in range(16):
                quants[out + l] = (chunk[l] >> shift) & 0x03
            out += 16
            for l in range(16):
                quants[out + l] = (chunk[l + 16] >> shift) & 0x03
            out += 16
    return Q2KBlock(d, dmin, scales, quants)


def dequantize_q2k_block(blk: Q2KBlock) -> List[float]:
    out = [0.0] * QK_K
    for sub in range(16):
        packed = blk.scales[sub]
        dl = blk.d * (packed & 0x0F)
        ml = blk.dmin * (packed >> 4)
        base = sub * 16
        for i in range(16):
            out[base + i] = dl * blk.quants[base + i] - ml
    return out


def _unpack_q3k_scales(raw: Sequence[int]) -> List[int]:
    scales: List[int] = []
    for k in range(16):
        low = raw[k] & 0x0F if k < 8 else (raw[k - 8] >> 4) & 0x0F
        high = (raw[8 + (k % 4)] >> (2 * (k // 4))) & 0x03
        scales.append(((low | (high << 4)) & 0x3F) - 32)
    return scales


def unpack_q3k_block(block: bytes) -> Q3KBlock:
    _check_len(block, Q3K_BLOCK_BYTES, "Q3_K")
    d = _half_at(block, Q3K_HDR_OFFSET)
    hmask = block[0:Q3K_HMASK_BYTES]
    qs = block[Q3K_HMASK_BYTES:Q3K_HMASK_BYTES + Q3K_QS_BYTES]
    raw_scales = block[Q3K_HMASK_BYTES + Q3K_QS_BYTES:
                      Q3K_HMASK_BYTES + Q3K_QS_BYTES + Q3K_SCALE_BYTES]
    scales = _unpack_q3k_scales(raw_scales)

    quants = [0] * QK_K
    high_bits = [0] * QK_K
    out = 0
    for half in range(2):
        qbase = half * 32
        for j in range(4):
            shift = 2 * j
            mbit = half * 4 + j
            chunk = qs[qbase:qbase + 32]
            for l in range(16):
                low = (chunk[l] >> shift) & 0x03
                hb = (hmask[l] >> mbit) & 0x01
                high_bits[out + l] = hb
                quants[out + l] = low - (0 if hb else 4)
            out += 16
            for l in range(16):
                low = (chunk[l + 16] >> shift) & 0x03
                hb = (hmask[l + 16] >> mbit) & 0x01
                high_bits[out + l] = hb
                quants[out + l] = low - (0 if hb else 4)
            out += 16
    return Q3KBlock(d, scales, quants, high_bits)


def dequantize_q3k_block(blk: Q3KBlock) -> List[float]:
    out = [0.0] * QK_K
    for sub in range(16):
        dl = blk.d * blk.scales[sub]
        base = sub * 16
        for i in range(16):
            out[base + i] = dl * blk.quants[base + i]
    return out


def _split_blocks(data: bytes, n_elements: int, block_bytes: int,
                  label: str) -> List[bytes]:
    if n_elements < 0 or n_elements % QK_K:
        raise GGUFUnpackError(
            f"element count {n_elements} is not a multiple of {QK_K}")
    n_blocks = n_elements // QK_K
    expected = n_blocks * block_bytes
    if len(data) != expected:
        raise GGUFUnpackError(
            f"{n_blocks} {label} blocks need {expected} bytes, got {len(data)}")
    return [data[b * block_bytes:(b + 1) * block_bytes] for b in range(n_blocks)]


def unpack_q2k(data: bytes, n_elements: int) -> List[float]:
    """Decode a whole Q2_K tensor (``n_elements`` must be a multiple of 256)."""
    out: List[float] = []
    for block in _split_blocks(data, n_elements, Q2K_BLOCK_BYTES, "Q2_K"):
        out.extend(dequantize_q2k_block(unpack_q2k_block(block)))
    return out


def unpack_q3k(data: bytes, n_elements: int) -> List[float]:
    """Decode a whole Q3_K tensor (``n_elements`` must be a multiple of 256)."""
    out: List[float] = []
    for block in _split_blocks(data, n_elements, Q3K_BLOCK_BYTES, "Q3_K"):
        out.extend(dequantize_q3k_block(unpack_q3k_block(block)))
    return out


def parity_checksum(values: Sequence[float]) -> str:
    """SHA-256 over the little-endian float32 representation of decoded weights."""
    payload = struct.pack(f"<{len(values)}f", *values)
    return hashlib.sha256(payload).hexdigest()


def parity_check(qtype: str, data: bytes, n_elements: int) -> ParityReport:
    """Decode and summarise a tensor so kernels can be compared bit-for-bit."""
    kind = qtype.upper().replace("-", "_").replace("_K", "_K")
    if kind == "Q2_K":
        values, blocks = unpack_q2k(data, n_elements), Q2K_BLOCK_BYTES
    elif kind == "Q3_K":
        values, blocks = unpack_q3k(data, n_elements), Q3K_BLOCK_BYTES
    else:
        raise GGUFUnpackError(f"unsupported qtype for parity check: {qtype!r}")
    return ParityReport(
        qtype="Q2_K" if kind == "Q2_K" else "Q3_K",
        blocks=(n_elements // QK_K),
        elements=len(values),
        checksum=parity_checksum(values),
        all_finite=all(v == v and v not in (float("inf"), float("-inf"))
                       for v in values),
    )


def main() -> int:
    # All-zero Q2_K block decodes to zeros.
    assert unpack_q2k(bytes(Q2K_BLOCK_BYTES), QK_K) == [0.0] * QK_K
    # Q2_K: d=1, dmin=0, scale 0 = 1, first 2-bit code = 1 -> 1.0.
    blk = bytearray(Q2K_BLOCK_BYTES)
    struct.pack_into("<ee", blk, Q2K_HDR_OFFSET, 1.0, 0.0)
    blk[0] = 1
    blk[Q2K_SCALE_BYTES] = 1
    vals = unpack_q2k(bytes(blk), QK_K)
    assert vals[0] == 1.0 and vals[1] == 0.0, vals[:2]
    # Q3_K: scale -32.. -> choose packed 33 => signed +1; high bit set => code 0..3.
    q3 = bytearray(Q3K_BLOCK_BYTES)
    struct.pack_into("<e", q3, Q3K_HDR_OFFSET, 1.0)
    q3[0] = 0xFF                       # all hmask bits set
    q3[Q3K_HMASK_BYTES] = 1            # low 2-bit code 1 in lane 0 / shift 0
    # Scale 0 packed value 33 (= 1 low nibble + high bits 2) -> signed +1.
    q3[Q3K_HMASK_BYTES + Q3K_QS_BYTES] = 1
    q3[Q3K_HMASK_BYTES + Q3K_QS_BYTES + 8] = 2  # high 2 bits of scale 0
    vals3 = unpack_q3k(bytes(q3), QK_K)
    # Lane 1 has hmask bit 0 -> code 0 - 4 = -4 at scale +1.
    assert vals3[0] == 1.0 and vals3[1] == -4.0, vals3[:2]
    report = parity_check("Q3-K", bytes(q3), QK_K)
    assert report.elements == QK_K and report.all_finite
    print("ATLAS3-010-R2_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
