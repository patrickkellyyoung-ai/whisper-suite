"""GGUF IQ4_NL and IQ4_XS lookup-table dequantizers.

Both formats store 4-bit indices into a fixed non-linear table `KVALUES_IQ4NL`
(the ggml table) rather than a linear grid.

IQ4_NL (ggml type 20): 32-weight blocks, 18 bytes each
    bytes 0..2   d   fp16 block scale
    bytes 2..18  qs  16 bytes; low nibble of qs[j] is weight j, high nibble is weight j+16
    y = d * KVALUES_IQ4NL[nibble]

IQ4_XS (ggml type 23): 256-weight super-blocks, 136 bytes each
    bytes 0..2    d        fp16 super-block scale
    bytes 2..4    scales_h uint16, two high bits for each of 8 sub-block scales
    bytes 4..8    scales_l 4 bytes, low nibble for two sub-block scales each
    bytes 8..136  qs       128 bytes; sub-block ib uses qs[16*ib : 16*ib+16]
    ls_ib = ((scales_l[ib//2] >> 4*(ib%2)) & 0xF) | (((scales_h >> 2*ib) & 3) << 4)
    dl_ib = d * (ls_ib - 32)
    y = dl_ib * KVALUES_IQ4NL[nibble]

Deliverable: whisper_atlas/atlas/native/gguf/iq4_unpack.py
"""
from __future__ import annotations

import sys

import numpy as np

GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ4_XS = 23

IQ4NL_BLOCK = 32
IQ4NL_BYTES = 18
IQ4XS_SUPER = 256
IQ4XS_BYTES = 136

KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)


def _need(raw: bytes, n: int, per: int, name: str) -> None:
    if n < 0:
        raise ValueError("block count must be non-negative")
    if len(raw) < n * per:
        raise ValueError(f"need {n * per} bytes for {n} {name} blocks, got {len(raw)}")


def dequant_iq4_nl(raw: bytes, n_blocks: int) -> np.ndarray:
    """Dequantise IQ4_NL blocks to a flat float32 array of n_blocks * 32 values."""
    _need(raw, n_blocks, IQ4NL_BYTES, "IQ4_NL")
    if n_blocks == 0:
        return np.zeros(0, dtype=np.float32)
    buf = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * IQ4NL_BYTES).reshape(n_blocks, IQ4NL_BYTES)
    d = buf[:, 0:2].copy().view("<f2").astype(np.float32).reshape(n_blocks)
    qs = buf[:, 2:18]
    lo = KVALUES_IQ4NL[qs & 0xF]
    hi = KVALUES_IQ4NL[qs >> 4]
    vals = np.concatenate([lo, hi], axis=1)  # (n, 32): first 16 low nibbles, then 16 high
    return (vals * d[:, None]).reshape(-1).astype(np.float32)


def dequant_iq4_xs(raw: bytes, n_blocks: int) -> np.ndarray:
    """Dequantise IQ4_XS super-blocks to a flat float32 array of n_blocks * 256 values."""
    _need(raw, n_blocks, IQ4XS_BYTES, "IQ4_XS")
    out = np.zeros(n_blocks * IQ4XS_SUPER, dtype=np.float32)
    for b in range(n_blocks):
        blk = raw[b * IQ4XS_BYTES:(b + 1) * IQ4XS_BYTES]
        d = float(np.frombuffer(blk, dtype="<f2", count=1, offset=0)[0])
        scales_h = int(np.frombuffer(blk, dtype="<u2", count=1, offset=2)[0])
        scales_l = np.frombuffer(blk, dtype=np.uint8, count=4, offset=4)
        qs = np.frombuffer(blk, dtype=np.uint8, count=128, offset=8)
        base = b * IQ4XS_SUPER
        for ib in range(8):
            ls = int((int(scales_l[ib // 2]) >> (4 * (ib % 2))) & 0xF)
            ls |= ((scales_h >> (2 * ib)) & 3) << 4
            dl = np.float32(d * (ls - 32))
            chunk = qs[16 * ib:16 * ib + 16]
            lo = KVALUES_IQ4NL[chunk & 0xF]
            hi = KVALUES_IQ4NL[chunk >> 4]
            seg = np.concatenate([lo, hi]) * dl
            out[base + 32 * ib: base + 32 * ib + 32] = seg
    return out


def main() -> int:
    """Self-check: one block of each format against hand-computed values."""
    nl = np.zeros(IQ4NL_BYTES, dtype=np.uint8)
    nl[0:2] = np.array([2.0], dtype="<f2").view(np.uint8)
    nl[2] = 0x80  # low nibble 0 -> -127, high nibble 8 -> 1
    out = dequant_iq4_nl(nl.tobytes(), 1)
    assert out[0] == np.float32(2.0 * -127) and out[16] == np.float32(2.0 * 1)
    xs = np.zeros(IQ4XS_BYTES, dtype=np.uint8)
    xs[0:2] = np.array([1.0], dtype="<f2").view(np.uint8)
    xs[2:4] = np.array([0], dtype="<u2").view(np.uint8)  # high bits zero
    xs[4] = 0x20  # ib=0 ls = 0 -> dl = (0-32)*1 = -32 ; ib=1 ls = 2 -> dl = -30
    xs[8] = 0x0F  # element 0 nibble 15 -> 113 ; element 16 nibble 0 -> -127
    out2 = dequant_iq4_xs(xs.tobytes(), 1)
    assert out2[0] == np.float32(-32 * 113.0)
    assert out2[16] == np.float32(-32 * -127.0)
    print("IQ4_UNPACK_SELFTEST: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
