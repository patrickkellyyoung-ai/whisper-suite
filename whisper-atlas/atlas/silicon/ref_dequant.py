"""SILICON-045: CPU reference decoders (mathematical oracle) for Q4_K, Q6_K,
IQ4_XS and IQ4_NL - the ground truth the NVRTC CUDA kernels are checked
against.

Zero llama.cpp at runtime: layouts and formulas below were transcribed
from the ggml block definitions and ``dequantize_row_*`` loops (ggml
``block_q*_K`` / ``block_iq4_*`` structs and the int8 ``kvalues_iq4nl``
table), which is exactly what an oracle must be - boring, literal, and
slow-path correct. The CUDA kernels under ``atlas/silicon/kernels/`` are
then proven bit-exact (within fp32 rounding) against these functions by
the accuracy suites (SILICON-046/047/048); this module never calls the
NVRTC driver itself, because an oracle that depends on the thing it
checks proves nothing.

Formats (ggml block layouts):

  Q4_K   144 B / 256 vals: f16 d, f16 dmin, scales[12] (6-bit sub-scales
         and mins for 8x32 sub-blocks, packed per get_scale_min_k4),
         qs[128] nibbles (low nibble = even sub-block of each 64-chunk).
         y = d*scale*q - dmin*min.
  Q6_K   210 B / 256 vals: ql[128], qh[64], int8 scales[16], f16 d.
         6-bit q assembled from low nibble + 2 high bits, minus 32,
         scaled by d * scales[sub-block of 16].
  IQ4_NL  18 B / 32 vals: f16 d, qs[16]; y = d * IQ4NL_TABLE[nibble]
         (low nibbles first half, high nibbles second half).
  IQ4_XS 136 B / 256 vals: f16 d, u16 scales_h, scales_l[4], qs[128];
         per-32 sub-block 6-bit scale ls, dl = d*(ls-32), then the
         IQ4_NL table lookup per nibble.

The IQ4NL table is the int8-scaled codebook (-127..113) exactly as ggml
stores it: quantizers fold magnitude into d, so dequantization is
``d * table[idx]`` with the table used verbatim, not renormalized.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ggml kvalues_iq4nl (int8-scaled NL codebook, ggml-common.h).
IQ4NL_TABLE: Tuple[int, ...] = (
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113,
)

BLOCK_BYTES = {"Q4_K": 144, "Q6_K": 210, "IQ4_NL": 18, "IQ4_XS": 136}
BLOCK_ELEMS = {"Q4_K": 256, "Q6_K": 256, "IQ4_NL": 32, "IQ4_XS": 256}
GGML_TYPE_IDS = {"Q4_K": 12, "Q6_K": 14, "IQ4_XS": 23, "IQ4_NL": 20}


class RefDequantError(ValueError):
    """Malformed block bytes or unsupported dtype for the oracle."""


def _f16(data: bytes, offset: int) -> float:
    return struct.unpack_from("<e", data, offset)[0]


def _check_block(data: bytes, dtype: str) -> int:
    block_bytes = BLOCK_BYTES[dtype]
    if len(data) % block_bytes != 0:
        raise RefDequantError(
            f"{dtype} data length {len(data)} is not a multiple of block size {block_bytes}"
        )
    return len(data) // block_bytes


def _scale_min_k4(j: int, scales: bytes) -> Tuple[int, int]:
    """ggml get_scale_min_k4: unpack 6-bit sub-scale/min for sub-block j."""
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    return (
        (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4),
        (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
    )


def dequantize_q4_k(data: bytes) -> List[float]:
    """Q4_K super-blocks -> floats. Mirrors dequantize_row_q4_K exactly."""
    blocks = _check_block(data, "Q4_K")
    out: List[float] = []
    for block_index in range(blocks):
        base = block_index * 144
        d = _f16(data, base)
        dmin = _f16(data, base + 2)
        scales = data[base + 4:base + 16]
        qs = data[base + 16:base + 144]
        isub = 0
        qpos = 0
        for _chunk in range(4):  # 4 chunks of 64 elements
            sc0, m0 = _scale_min_k4(isub, scales)
            sc1, m1 = _scale_min_k4(isub + 1, scales)
            d1, mm1 = d * sc0, dmin * m0
            d2, mm2 = d * sc1, dmin * m1
            for l in range(32):
                out.append(d1 * (qs[qpos + l] & 0xF) - mm1)
            for l in range(32):
                out.append(d2 * (qs[qpos + l] >> 4) - mm2)
            qpos += 32
            isub += 2
    return out


def dequantize_q6_k(data: bytes) -> List[float]:
    """Q6_K blocks -> floats. Mirrors dequantize_row_q6_K exactly."""
    blocks = _check_block(data, "Q6_K")
    out: List[float] = []
    for block_index in range(blocks):
        base = block_index * 210
        ql = data[base:base + 128]
        qh = data[base + 128:base + 192]
        scales = data[base + 192:base + 208]
        d = _f16(data, base + 208)
        block_out: List[float] = [0.0] * 256
        for half in range(2):
            ql_base = half * 64
            qh_base = half * 32
            sc_base = half * 8
            out_base = half * 128
            for l in range(32):
                isub = l // 16
                q1 = ((ql[ql_base + l] & 0xF) | (((qh[qh_base + l] >> 0) & 3) << 4)) - 32
                q2 = ((ql[ql_base + l + 32] & 0xF) | (((qh[qh_base + l] >> 2) & 3) << 4)) - 32
                q3 = ((ql[ql_base + l] >> 4) | (((qh[qh_base + l] >> 4) & 3) << 4)) - 32
                q4 = ((ql[ql_base + l + 32] >> 4) | (((qh[qh_base + l] >> 6) & 3) << 4)) - 32
                block_out[out_base + l] = d * scales[sc_base + isub] * q1
                block_out[out_base + l + 32] = d * scales[sc_base + isub + 2] * q2
                block_out[out_base + l + 64] = d * scales[sc_base + isub + 4] * q3
                block_out[out_base + l + 96] = d * scales[sc_base + isub + 6] * q4
        out.extend(block_out)
    return out


def dequantize_iq4_nl(data: bytes) -> List[float]:
    """IQ4_NL blocks (32 vals each) -> floats via the NL codebook."""
    blocks = _check_block(data, "IQ4_NL")
    out: List[float] = []
    for block_index in range(blocks):
        base = block_index * 18
        d = _f16(data, base)
        qs = data[base + 2:base + 18]
        for j in range(16):
            out.append(d * IQ4NL_TABLE[qs[j] & 0xF])
        for j in range(16):
            out.append(d * IQ4NL_TABLE[qs[j] >> 4])
    return out


def dequantize_iq4_xs(data: bytes) -> List[float]:
    """IQ4_XS blocks -> floats. Mirrors dequantize_row_iq4_xs exactly."""
    blocks = _check_block(data, "IQ4_XS")
    out: List[float] = []
    for block_index in range(blocks):
        base = block_index * 136
        d = _f16(data, base)
        scales_h = struct.unpack_from("<H", data, base + 2)[0]
        scales_l = data[base + 4:base + 8]
        qs = data[base + 8:base + 136]
        qpos = 0
        for ib in range(8):
            ls = ((scales_l[ib // 2] >> (4 * (ib % 2))) & 0xF) | (((scales_h >> (2 * ib)) & 3) << 4)
            dl = d * (ls - 32)
            for j in range(16):
                out.append(dl * IQ4NL_TABLE[qs[qpos + j] & 0xF])
            for j in range(16):
                out.append(dl * IQ4NL_TABLE[qs[qpos + j] >> 4])
            qpos += 16
    return out


_DECODERS = {
    "Q4_K": dequantize_q4_k,
    "Q6_K": dequantize_q6_k,
    "IQ4_NL": dequantize_iq4_nl,
    "IQ4_XS": dequantize_iq4_xs,
}


def dequantize(dtype: str, data: bytes) -> List[float]:
    """Dispatch by dtype name (case-insensitive); unknown names raise."""
    key = str(dtype).upper()
    decoder = _DECODERS.get(key)
    if decoder is None:
        raise RefDequantError(
            f"unsupported dtype for reference oracle: {dtype!r} "
            f"(supported: {sorted(_DECODERS)})"
        )
    return decoder(bytes(data))


def dequantize_by_type_id(type_id: int, data: bytes) -> List[float]:
    """Dispatch by ggml type id (Q4_K=12, Q6_K=14, IQ4_NL=20, IQ4_XS=23)."""
    for name, tid in GGML_TYPE_IDS.items():
        if tid == type_id:
            return dequantize(name, data)
    raise RefDequantError(f"unsupported ggml type id for reference oracle: {type_id}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    # Q6_K known-answer: d=1.0, all scales 1, ql/qh zero -> q=-32 everywhere.
    q6_block = bytes(128) + bytes(64) + bytes([1] * 16) + struct.pack("<e", 1.0)
    q6 = dequantize_q6_k(q6_block)
    check("Q6_K zero payload decodes to -32*d*sc", len(q6) == 256 and all(v == -32.0 for v in q6))

    # IQ4_NL known-answer: d=2.0, all nibbles index 0 -> 2 * -127.
    nl_block = struct.pack("<e", 2.0) + bytes(16)
    nl = dequantize_iq4_nl(nl_block)
    check("IQ4_NL table[0] applied with d", len(nl) == 32 and all(v == 2.0 * -127 for v in nl))

    # Q4_K known-answer: d=0.5, dmin=0.25, sub0 scale2/min1 (scales[0]=2, scales[4]=1).
    q4_scales = bytearray(12)
    q4_scales[0] = 2
    q4_scales[4] = 1
    q4_block = struct.pack("<ee", 0.5, 0.25) + bytes(q4_scales) + bytes([0x21] * 128)
    q4 = dequantize_q4_k(q4_block)
    check("Q4_K sub0 low nibbles use scale2/min1", q4[0] == 0.5 * 2 * 1 - 0.25 * 1)
    check("Q4_K sub1 nibbles use scale0/min0", q4[32] == 0.0)

    # IQ4_XS known-answer: d=1.0, all scales_l 0 / scales_h 0 -> ls=0 -> dl=-32.
    xs_block = struct.pack("<eH", 1.0, 0) + bytes(4) + bytes(128)
    xs = dequantize_iq4_xs(xs_block)
    check("IQ4_XS ls=0 gives dl=-32 times table[0]", len(xs) == 256 and xs[0] == -32 * -127)

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"SILICON045_REFDEQ_FAIL {failed}/{len(checks)}")
        return 1
    print(f"SILICON045_REFDEQ_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
