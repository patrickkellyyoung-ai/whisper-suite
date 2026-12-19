"""GGUF Q6_K block unpacker and 6-bit sign-extended decoder (ATLAS3-007-R2).

A Q6_K super-block covers QK_K = 256 weights in 210 bytes:

    ql[128]   low 4 bits of each weight
    qh[64]    high 2 bits of each weight, four weights per byte
    scales[16] signed int8 sub-block scales (one per 16 weights)
    d         fp16 super-block scale

Each weight is an unsigned 6-bit value q in [0, 63]. Subtracting 32 sign-extends
it into [-32, 31]. The real value is d * scales[sub] * (q - 32).

The bit layout follows the ggml reference dequantize_row_q6_K. Each 128-weight
half uses 64 bytes of ql and 32 bytes of qh. Within a half, for l in 0..31:
    y[l+0]  = low nibble of ql[l+0]  | bits 0-1 of qh[l] << 4
    y[l+32] = low nibble of ql[l+32] | bits 2-3 of qh[l] << 4
    y[l+64] = high nibble of ql[l+0] | bits 4-5 of qh[l] << 4
    y[l+96] = high nibble of ql[l+32]| bits 6-7 of qh[l] << 4

No numpy and no llama.cpp: this is pure Python, so the output can be checked
against the spec bit by bit.
"""

from __future__ import annotations

import struct
import sys
from typing import List, Sequence

QK_K = 256
BLOCK_BYTES = 210
QL_BYTES = 128
QH_BYTES = 64
SCALE_BYTES = 16

ERR_SIZE = "bad_size"


class Q6KError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _sub_scales(raw: bytes) -> List[int]:
    return [b - 256 if b >= 128 else b for b in raw]


def unpack_block(block: bytes) -> List[float]:
    """Decode one 210-byte Q6_K block into 256 float weights."""
    if len(block) != BLOCK_BYTES:
        raise Q6KError(ERR_SIZE, f"a Q6_K block is {BLOCK_BYTES} bytes, got {len(block)}")
    ql = block[0:QL_BYTES]
    qh = block[QL_BYTES:QL_BYTES + QH_BYTES]
    scales = _sub_scales(block[QL_BYTES + QH_BYTES:QL_BYTES + QH_BYTES + SCALE_BYTES])
    d = struct.unpack("<e", block[BLOCK_BYTES - 2:BLOCK_BYTES])[0]

    out = [0.0] * QK_K
    for half in range(2):
        ql_h = ql[half * 64:(half + 1) * 64]
        qh_h = qh[half * 32:(half + 1) * 32]
        sc_h = scales[half * 8:(half + 1) * 8]
        base = half * 128
        for l in range(32):
            is_ = l // 16
            qh_byte = qh_h[l]
            q1 = ((ql_h[l] & 0x0F) | (((qh_byte >> 0) & 3) << 4)) - 32
            q2 = ((ql_h[l + 32] & 0x0F) | (((qh_byte >> 2) & 3) << 4)) - 32
            q3 = ((ql_h[l] >> 4) | (((qh_byte >> 4) & 3) << 4)) - 32
            q4 = ((ql_h[l + 32] >> 4) | (((qh_byte >> 6) & 3) << 4)) - 32
            out[base + l] = d * sc_h[is_ + 0] * q1
            out[base + l + 32] = d * sc_h[is_ + 2] * q2
            out[base + l + 64] = d * sc_h[is_ + 4] * q3
            out[base + l + 96] = d * sc_h[is_ + 6] * q4
    return out


def unpack_row(data: bytes, n_weights: int) -> List[float]:
    """Decode a row of n_weights weights stored as consecutive Q6_K blocks."""
    if n_weights % QK_K != 0:
        raise Q6KError(ERR_SIZE, f"row length {n_weights} is not a multiple of {QK_K}")
    n_blocks = n_weights // QK_K
    if len(data) != n_blocks * BLOCK_BYTES:
        raise Q6KError(ERR_SIZE, f"expected {n_blocks * BLOCK_BYTES} bytes, got {len(data)}")
    out: List[float] = []
    for i in range(n_blocks):
        out.extend(unpack_block(data[i * BLOCK_BYTES:(i + 1) * BLOCK_BYTES]))
    return out


def main() -> int:
    """Run the ATLAS3-007-R2 suite and print the pass token only after pytest succeeds."""
    import subprocess
    import sys
    from pathlib import Path

    suite = Path(__file__).resolve().parents[3] / "tests" / "test_atlas3_007_q6k.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-600:])
    if res.returncode != 0:
        print(res.stderr[-600:], file=sys.stderr)
        return 1
    print("ATLAS3-007-R2 PASS: GGUF Q6_K unpacker and 6-bit decoder verified")
    return 0


def pack_block(q: Sequence[int], scales: Sequence[int], d: float) -> bytes:
    """Reference encoder that produces the exact bit layout. Used by tests to round-trip."""
    if len(q) != QK_K or len(scales) != SCALE_BYTES:
        raise Q6KError(ERR_SIZE, "need 256 weights and 16 scales")
    for v in q:
        if not (-32 <= v <= 31):
            raise Q6KError("out_of_range", f"{v} is outside [-32, 31]")
    ql = bytearray(QL_BYTES)
    qh = bytearray(QH_BYTES)
    for half in range(2):
        base = half * 128
        for l in range(32):
            u = [v + 32 for v in (q[base + l], q[base + l + 32], q[base + l + 64], q[base + l + 96])]
            ql[half * 64 + l] = (u[0] & 0x0F) | ((u[2] & 0x0F) << 4)
            ql[half * 64 + l + 32] = (u[1] & 0x0F) | ((u[3] & 0x0F) << 4)
            qh[half * 32 + l] = ((u[0] >> 4) & 3) | (((u[1] >> 4) & 3) << 2) \
                | (((u[2] >> 4) & 3) << 4) | (((u[3] >> 4) & 3) << 6)
    sc = bytes((s & 0xFF) for s in scales)
    return bytes(ql) + bytes(qh) + sc + struct.pack("<e", d)


if __name__ == "__main__":
    sys.exit(main())
