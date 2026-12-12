"""Quantized embedding row lookup without full table dequantization."""
from __future__ import annotations

import struct
from typing import Iterable


def _f16_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits))[0]


def _bf16_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits << 16))[0]


def lookup_embedding_rows(
    buf: memoryview | bytes,
    token_ids: Iterable[int],
    hidden_dim: int,
    dtype: str,
) -> list[list[float]]:
    """Dequantize only the requested token rows from BF16, F16, F32, or Q8_0 embedding buffers."""
    mv = memoryview(buf)
    dt = dtype.upper()
    out: list[list[float]] = []

    if dt == "F32":
        row_bytes = hidden_dim * 4
        for tid in token_ids:
            off = tid * row_bytes
            out.append(list(struct.unpack(f"<{hidden_dim}f", mv[off : off + row_bytes])))
        return out

    if dt == "BF16":
        row_bytes = hidden_dim * 2
        for tid in token_ids:
            off = tid * row_bytes
            vals = struct.unpack(f"<{hidden_dim}H", mv[off : off + row_bytes])
            out.append([_bf16_to_f32(v) for v in vals])
        return out

    if dt == "F16":
        row_bytes = hidden_dim * 2
        for tid in token_ids:
            off = tid * row_bytes
            vals = struct.unpack(f"<{hidden_dim}H", mv[off : off + row_bytes])
            out.append([_f16_to_f32(v) for v in vals])
        return out

    if dt == "Q8_0":
        if hidden_dim % 32 != 0:
            raise ValueError("Q8_0 hidden_dim must be a multiple of 32")
        blocks_per_row = hidden_dim // 32
        row_bytes = blocks_per_row * 34
        for tid in token_ids:
            off = tid * row_bytes
            row: list[float] = []
            for b in range(blocks_per_row):
                boff = off + b * 34
                scale_bits = struct.unpack("<H", mv[boff : boff + 2])[0]
                scale = _f16_to_f32(scale_bits)
                qs = struct.unpack("<32b", mv[boff + 2 : boff + 34])
                row.extend(q * scale for q in qs)
            out.append(row)
        return out

    raise ValueError(f"Unsupported embedding dtype: {dtype}")


def main() -> int:
    # Verify BF16 row lookup without touching other rows
    row0 = struct.pack("<2H", 0x3F80, 0x4000)  # 1.0, 2.0 in BF16
    row1 = struct.pack("<2H", 0x4040, 0x4080)  # 3.0, 4.0 in BF16
    table = row0 + row1
    res = lookup_embedding_rows(table, [1], hidden_dim=2, dtype="BF16")
    assert res == [[3.0, 4.0]]
    print("QUANT_EMBEDDING_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
