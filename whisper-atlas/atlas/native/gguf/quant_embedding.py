"""Quantized embedding table direct row-lookup kernel (Q4_K/Q6_K/Q8_0) for Whisper ATLAS v3.0."""

from __future__ import annotations

import struct
from typing import Dict, Iterable, List, Sequence, Tuple

Q8_0_BLOCK_SIZE = 32
Q8_0_BYTES = 34  # 2B fp16 scale + 32B int8 quants

QK_K = 256
Q4_K_BYTES = 144  # 2B d + 2B dmin + 12B scales + 128B qs
Q6_K_BYTES = 210  # 128B ql + 64B qh + 16B scales + 2B d


def dequant_q8_0_block(block: bytes) -> List[float]:
    if len(block) != Q8_0_BYTES:
        raise ValueError(f"Q8_0 block must be {Q8_0_BYTES} bytes, got {len(block)}")
    (d,) = struct.unpack_from("<e", block, 0)
    quants = struct.unpack_from("<32b", block, 2)
    return [float(d) * float(q) for q in quants]


def dequant_q4_k_block(block: bytes) -> List[float]:
    if len(block) != Q4_K_BYTES:
        raise ValueError(f"Q4_K block must be {Q4_K_BYTES} bytes, got {len(block)}")
    d, dmin = struct.unpack_from("<ee", block, 0)
    scales_raw = block[4:16]
    qs = block[16:144]

    out: List[float] = [0.0] * QK_K
    for j in range(0, QK_K, 64):
        idx = j // 32
        sc1 = scales_raw[idx] & 0x3F
        m1 = scales_raw[idx + 4] & 0x3F
        sc2 = scales_raw[idx + 1] & 0x3F
        m2 = scales_raw[idx + 5] & 0x3F

        d1 = float(d) * sc1
        min1 = float(dmin) * m1
        d2 = float(d) * sc2
        min2 = float(dmin) * m2

        q_off = j // 2
        for l in range(32):
            b = qs[q_off + l]
            out[j + l] = d1 * float(b & 0x0F) - min1
            out[j + 32 + l] = d2 * float((b >> 4) & 0x0F) - min2
    return out


def dequant_q6_k_block(block: bytes) -> List[float]:
    if len(block) != Q6_K_BYTES:
        raise ValueError(f"Q6_K block must be {Q6_K_BYTES} bytes, got {len(block)}")
    ql = block[0:128]
    qh = block[128:192]
    scales = struct.unpack_from("<16b", block, 192)
    (d,) = struct.unpack_from("<e", block, 208)

    out: List[float] = [0.0] * QK_K
    for n in range(0, QK_K, 128):
        ql_off = n // 2
        qh_off = n // 4
        sc_off = n // 16
        for l in range(32):
            is_idx = l // 16
            q1 = ((ql[ql_off + l] & 0x0F) | (((qh[qh_off + l] >> 0) & 3) << 4)) - 32
            q2 = ((ql[ql_off + 32 + l] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) - 32
            q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) - 32
            q4 = ((ql[ql_off + 32 + l] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) - 32

            out[n + l] = float(d) * float(scales[sc_off + is_idx + 0]) * float(q1)
            out[n + l + 32] = float(d) * float(scales[sc_off + is_idx + 2]) * float(q2)
            out[n + l + 64] = float(d) * float(scales[sc_off + is_idx + 4]) * float(q3)
            out[n + l + 96] = float(d) * float(scales[sc_off + is_idx + 6]) * float(q4)
    return out


_QUANT_SPECS: Dict[str, Tuple[int, int, object]] = {
    "Q8_0": (Q8_0_BLOCK_SIZE, Q8_0_BYTES, dequant_q8_0_block),
    "Q4_K": (QK_K, Q4_K_BYTES, dequant_q4_k_block),
    "Q6_K": (QK_K, Q6_K_BYTES, dequant_q6_k_block),
}


class QuantizedEmbeddingTable:
    """Direct row-lookup kernel over packed GGUF quantized embedding buffers."""

    def __init__(self, vocab_size: int, embed_dim: int, quant_type: str, buffer: bytes) -> None:
        if quant_type not in _QUANT_SPECS:
            raise ValueError(f"Unsupported quant_type {quant_type!r}; expected {tuple(_QUANT_SPECS)}")
        block_elems, block_bytes, dequant_fn = _QUANT_SPECS[quant_type]
        if embed_dim <= 0 or embed_dim % block_elems != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be a positive multiple of {block_elems}")
        self.vocab_size = int(vocab_size)
        self.embed_dim = int(embed_dim)
        self.quant_type = quant_type
        self.block_elems = block_elems
        self.block_bytes = block_bytes
        self._dequant_fn = dequant_fn
        self.blocks_per_row = embed_dim // block_elems
        self.row_bytes = self.blocks_per_row * block_bytes
        expected_bytes = self.vocab_size * self.row_bytes
        if len(buffer) != expected_bytes:
            raise ValueError(f"Buffer size {len(buffer)} != expected {expected_bytes}")
        self._buf = memoryview(buffer)

    def lookup_row(self, token_id: int) -> List[float]:
        if token_id < 0 or token_id >= self.vocab_size:
            raise IndexError(f"token_id {token_id} out of range [0, {self.vocab_size})")
        start = token_id * self.row_bytes
        row: List[float] = []
        for b in range(self.blocks_per_row):
            off = start + b * self.block_bytes
            row.extend(self._dequant_fn(bytes(self._buf[off : off + self.block_bytes])))
        return row

    def lookup_batch(self, token_ids: Iterable[int]) -> List[List[float]]:
        return [self.lookup_row(tid) for tid in token_ids]


def main() -> int:
    # Test Q8_0: 2 rows of 32 dims
    row0 = struct.pack("<e32b", 0.5, *([2] * 32))
    row1 = struct.pack("<e32b", 0.25, *([-4] * 32))
    tbl_q8 = QuantizedEmbeddingTable(2, 32, "Q8_0", row0 + row1)
    assert tbl_q8.lookup_row(0)[0] == 1.0
    assert tbl_q8.lookup_row(1)[31] == -1.0
    assert len(tbl_q8.lookup_batch([1, 0])) == 2

    # Test Q4_K: 1 row of 256 dims
    q4_block = struct.pack("<ee", 1.0, 0.0) + bytes([2] * 12) + bytes([0x31] * 128)
    tbl_q4 = QuantizedEmbeddingTable(1, 256, "Q4_K", q4_block)
    r_q4 = tbl_q4.lookup_row(0)
    assert len(r_q4) == 256
    assert abs(r_q4[0] - 2.0) < 1e-4
    assert abs(r_q4[32] - 6.0) < 1e-4

    # Test Q6_K: 1 row of 256 dims
    q6_block = bytes(128) + bytes(64) + struct.pack("<16b", *([1] * 16)) + struct.pack("<e", 0.5)
    tbl_q6 = QuantizedEmbeddingTable(1, 256, "Q6_K", q6_block)
    r_q6 = tbl_q6.lookup_row(0)
    assert len(r_q6) == 256
    assert abs(r_q6[0] - (-16.0)) < 1e-4

    print("PASS: ATLAS3-025-R2 quant_embedding verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
