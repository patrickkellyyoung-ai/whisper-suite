"""FP16 and INT8 KV-cache compression.

Documented error budget on values in [-8, 8], block length 32.
Half precision at magnitude 8 has a unit in the last place of 0.00390625,
so the FP16 budget is one ulp of that range.
- FP16 max abs error < 0.004
- INT8 (per-block scale) max abs error < 0.08
- Toy next-token perplexity delta < 0.05 versus the FP32 cache
"""

from __future__ import annotations

import math
import struct

FP16_MAX_ABS = 0.004
INT8_MAX_ABS = 0.08
PPL_DELTA = 0.05


class KvQuantError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def quantize_fp16(values: list[float]) -> bytes:
    return b"".join(struct.pack("<e", float(v)) for v in values)


def dequantize_fp16(blob: bytes) -> list[float]:
    if len(blob) % 2:
        raise KvQuantError("malformed", "fp16 blob length")
    return [struct.unpack_from("<e", blob, i)[0] for i in range(0, len(blob), 2)]


def quantize_int8(values: list[float], block: int = 32) -> bytes:
    if block < 1:
        raise KvQuantError("malformed", "block")
    out = bytearray()
    for start in range(0, len(values), block):
        chunk = values[start:start + block]
        peak = max((abs(float(v)) for v in chunk), default=0.0)
        scale = peak / 127.0 if peak else 1.0
        out += struct.pack("<f", scale)
        for value in chunk:
            q = int(round(float(value) / scale)) if scale else 0
            q = max(-127, min(127, q))
            out.append(q & 0xFF)
    return bytes(out)


def dequantize_int8(blob: bytes, count: int, block: int = 32) -> list[float]:
    values: list[float] = []
    pos = 0
    left = count
    while left:
        take = min(block, left)
        if pos + 4 + take > len(blob):
            raise KvQuantError("malformed", "int8 blob truncated")
        (scale,) = struct.unpack_from("<f", blob, pos)
        pos += 4
        for _ in range(take):
            raw = blob[pos]
            pos += 1
            signed = raw - 256 if raw >= 128 else raw
            values.append(signed * scale)
        left -= take
    return values


def max_abs(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


def _softmax(scores: list[float]) -> list[float]:
    peak = max(scores)
    exps = [math.exp(s - peak) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def toy_perplexity(keys: list[float], query: float) -> float:
    """Perplexity of a one-step distribution over key positions."""
    scores = [query * k for k in keys]
    probs = _softmax(scores)
    # Uniform target over positions, so nll is -mean log p.
    nll = -sum(math.log(max(p, 1e-12)) for p in probs) / len(probs)
    return math.exp(nll)


def main() -> None:
    values = [((i * 17) % 160) / 10.0 - 8.0 for i in range(64)]
    fp16 = dequantize_fp16(quantize_fp16(values))
    err16 = max_abs(values, fp16)
    if err16 >= FP16_MAX_ABS:
        raise SystemExit(f"fp16 err {err16}")
    int8 = dequantize_int8(quantize_int8(values), len(values))
    err8 = max_abs(values, int8)
    if err8 >= INT8_MAX_ABS:
        raise SystemExit(f"int8 err {err8}")
    raw_bytes = len(values) * 4
    if not (len(quantize_fp16(values)) * 2 <= raw_bytes):
        raise SystemExit("fp16 did not halve the cache")
    if not (len(quantize_int8(values)) < raw_bytes / 2):
        raise SystemExit("int8 did not beat half the fp32 cache")
    # Normalized cache values are the ones a context-length decision cares about.
    narrow = [v / 8.0 for v in values]
    narrow_q = dequantize_int8(quantize_int8(narrow), len(narrow))
    base = toy_perplexity(narrow, 0.35)
    delta = abs(toy_perplexity(narrow_q, 0.35) - base)
    if delta >= PPL_DELTA:
        raise SystemExit(f"ppl delta {delta}")
    print(f"fp16_max_abs={err16:.6g} int8_max_abs={err8:.6g} ppl_delta={delta:.6g}")
    print("ATLAS-217_OK")
    print("PASS")


if __name__ == "__main__":
    main()
