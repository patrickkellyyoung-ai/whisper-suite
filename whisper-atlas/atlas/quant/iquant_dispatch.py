"""I-quant wiring for the mixed-precision matmul dispatcher (ATLAS-339).

``IQuantDispatcher`` extends ``atlas.quant.dispatcher.QuantMatmulDispatcher`` (ATLAS-323) so that a layer can
mix F32 norms with weights stored as REAL packed GGML blocks: IQ4_XS, IQ4_NL, Q4_K, Q5_K, Q6_K, Q8_0.  Weights are
referenced as raw block bytes (typically a read-only mmap view from ``GgufTensorSource(packed_quants=True)``)
and are decoded a few rows at a time inside ``matmul``, so a full weight matrix is never expanded to float32.

Every decoder here is validated against the reference C implementation (ggml ``dequantize_row_*``) in
``tests/test_iquant_dispatch.py``.

The remaining I-quant types (IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M) are REGISTERED but refuse to
execute with a typed ``UNSUPPORTED_DTYPE`` error: their decoding needs ggml's large non-linear grid tables, and
a plausible-looking approximation would silently produce wrong activations.  ``iquant_status()`` reports which
types are live.  Registering a faithful decoder later is one ``register_decoder`` call.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from atlas.errors import InvalidModelError, UnsupportedDtypeError
from atlas.quant.dispatcher import QuantMatmulDispatcher, QuantTensor
from atlas.quant.i_quants import dequantize_iq4_nl, dequantize_iq4_xs

Decoder = Callable[[Any, int], np.ndarray]

# qtype -> (elements per block, bytes per block)
BLOCK_LAYOUT: Dict[str, Tuple[int, int]] = {
    "F32": (1, 4), "F16": (1, 2), "BF16": (1, 2),
    "Q8_0": (32, 34),
    "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210),
    "IQ4_NL": (32, 18), "IQ4_XS": (256, 136),
    "IQ3_S": (256, 110), "IQ3_XXS": (256, 98), "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ2_S": (256, 82),
    "IQ1_S": (256, 50), "IQ1_M": (256, 56),
}
I_QUANT_TYPES = ("IQ4_NL", "IQ4_XS", "IQ3_S", "IQ3_XXS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_S", "IQ1_M")
PENDING_REASON = {t: "needs ggml's non-linear grid tables; no GGML-exact decoder is available yet" for t in
                  ("IQ3_S", "IQ3_XXS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_S", "IQ1_M")}


class IQuantUnsupportedError(UnsupportedDtypeError):
    def __init__(self, qtype: str, name: str, reason: str):
        super().__init__(cause=f"tensor {name!r} is {qtype}: {reason}")
        self.qtype = qtype
        self.message = f"UNSUPPORTED_DTYPE: tensor {name!r} is {qtype}: {reason}"
        self.args = (self.message,)

    def __str__(self) -> str:
        return self.message


# ------------------------------------------------------------------ block decoders (vectorized NumPy)
def _blocks(raw: Any, numel: int, qtype: str) -> np.ndarray:
    block, size = BLOCK_LAYOUT[qtype]
    if numel % block:
        raise InvalidModelError(f"{qtype}: {numel} elements is not a multiple of block size {block}")
    n = numel // block
    buf = np.frombuffer(raw, dtype=np.uint8)
    if buf.size < n * size:
        raise InvalidModelError(f"{qtype}: need {n * size} bytes for {numel} elements, got {buf.size}")
    return buf[: n * size].reshape(n, size)


def _f16(b: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(b).view("<f2").astype(np.float32)


def _scale_min_k4(sc12: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """ggml get_scale_min_k4 for all 8 sub-blocks: returns (scales, mins), each (n, 8) float32."""
    q = sc12.astype(np.uint16)
    sc = np.empty((q.shape[0], 8), dtype=np.float32)
    mn = np.empty_like(sc)
    for j in range(8):
        if j < 4:
            sc[:, j] = q[:, j] & 63
            mn[:, j] = q[:, j + 4] & 63
        else:
            sc[:, j] = (q[:, j + 4] & 0xF) | ((q[:, j - 4] >> 6) << 4)
            mn[:, j] = (q[:, j + 4] >> 4) | ((q[:, j] >> 6) << 4)
    return sc, mn


def decode_q4_k(raw: Any, numel: int) -> np.ndarray:
    b = _blocks(raw, numel, "Q4_K")
    d, dmin = _f16(b[:, 0:2])[:, 0], _f16(b[:, 2:4])[:, 0]
    sc, mn = _scale_min_k4(b[:, 4:16])
    qs = b[:, 16:144]
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for c in range(4):
        ql = qs[:, 32 * c: 32 * c + 32]
        out[:, 64 * c: 64 * c + 32] = (d * sc[:, 2 * c])[:, None] * (ql & 0xF) - (dmin * mn[:, 2 * c])[:, None]
        out[:, 64 * c + 32: 64 * c + 64] = (d * sc[:, 2 * c + 1])[:, None] * (ql >> 4) - (dmin * mn[:, 2 * c + 1])[:, None]
    return out.reshape(numel)


def decode_q5_k(raw: Any, numel: int) -> np.ndarray:
    b = _blocks(raw, numel, "Q5_K")
    d, dmin = _f16(b[:, 0:2])[:, 0], _f16(b[:, 2:4])[:, 0]
    sc, mn = _scale_min_k4(b[:, 4:16])
    qh, qs = b[:, 16:48], b[:, 48:176]
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for c in range(4):
        ql = qs[:, 32 * c: 32 * c + 32]
        u1, u2 = 1 << (2 * c), 1 << (2 * c + 1)
        lo = (ql & 0xF) + ((qh & u1) != 0) * 16
        hi = (ql >> 4) + ((qh & u2) != 0) * 16
        out[:, 64 * c: 64 * c + 32] = (d * sc[:, 2 * c])[:, None] * lo - (dmin * mn[:, 2 * c])[:, None]
        out[:, 64 * c + 32: 64 * c + 64] = (d * sc[:, 2 * c + 1])[:, None] * hi - (dmin * mn[:, 2 * c + 1])[:, None]
    return out.reshape(numel)


def decode_q6_k(raw: Any, numel: int) -> np.ndarray:
    b = _blocks(raw, numel, "Q6_K")
    ql_all, qh_all = b[:, 0:128], b[:, 128:192]
    sc_all = np.ascontiguousarray(b[:, 192:208]).view(np.int8).astype(np.float32)
    d = _f16(b[:, 208:210])[:, 0]
    out = np.empty((b.shape[0], 256), dtype=np.float32)
    for h in range(2):  # two 128-element halves
        ql, qh, sc = ql_all[:, 64 * h: 64 * h + 64], qh_all[:, 32 * h: 32 * h + 32], sc_all[:, 8 * h: 8 * h + 8]
        q1 = ((ql[:, :32] & 0xF) | (((qh >> 0) & 3) << 4)).astype(np.int16) - 32
        q2 = ((ql[:, 32:] & 0xF) | (((qh >> 2) & 3) << 4)).astype(np.int16) - 32
        q3 = ((ql[:, :32] >> 4) | (((qh >> 4) & 3) << 4)).astype(np.int16) - 32
        q4 = ((ql[:, 32:] >> 4) | (((qh >> 6) & 3) << 4)).astype(np.int16) - 32
        for k, q in enumerate((q1, q2, q3, q4)):
            s = np.repeat(sc[:, 2 * k: 2 * k + 2], 16, axis=1)  # scale index is = l // 16
            out[:, 128 * h + 32 * k: 128 * h + 32 * k + 32] = d[:, None] * s * q
    return out.reshape(numel)


def decode_q8_0(raw: Any, numel: int) -> np.ndarray:
    b = _blocks(raw, numel, "Q8_0")
    d = _f16(b[:, 0:2])
    q = np.ascontiguousarray(b[:, 2:34]).view(np.int8).astype(np.float32)
    return (d * q).reshape(numel)


def _float_decoder(dtype: str) -> Decoder:
    def dec(raw: Any, numel: int) -> np.ndarray:
        if dtype == "BF16":
            u = np.frombuffer(raw, dtype="<u2", count=numel).astype(np.uint32) << 16
            return u.view(np.float32).copy()
        return np.frombuffer(raw, dtype=dtype, count=numel).astype(np.float32)
    return dec


DEFAULT_DECODERS: Dict[str, Decoder] = {
    "F32": _float_decoder("<f4"), "F16": _float_decoder("<f2"), "BF16": _float_decoder("BF16"),
    "Q8_0": decode_q8_0, "Q4_K": decode_q4_k, "Q5_K": decode_q5_k, "Q6_K": decode_q6_k,
    "IQ4_NL": dequantize_iq4_nl, "IQ4_XS": dequantize_iq4_xs,
}


# ------------------------------------------------------------------ packed tensors
@dataclass(frozen=True)
class PackedTensor:
    """A weight matrix ``[out, in]`` (or a 1-D vector) stored as raw GGML block bytes."""

    name: str
    qtype: str
    shape: Tuple[int, ...]
    raw: Any  # bytes / memoryview / ndarray of uint8

    def __post_init__(self) -> None:
        qt = self.qtype.upper()
        if qt not in BLOCK_LAYOUT:
            raise InvalidModelError(f"{self.name}: unknown quant type {self.qtype!r}")
        block, size = BLOCK_LAYOUT[qt]
        numel = int(np.prod(self.shape))
        row = self.shape[-1]
        if row % block:
            raise InvalidModelError(f"{self.name}: row length {row} is not a multiple of {qt} block size {block}")
        need = numel // block * size
        have = np.frombuffer(self.raw, dtype=np.uint8).size
        if have != need:
            raise InvalidModelError(f"{self.name}: {qt} {self.shape} needs exactly {need} bytes, got {have}")

    @property
    def row_bytes(self) -> int:
        block, size = BLOCK_LAYOUT[self.qtype.upper()]
        return self.shape[-1] // block * size

    @classmethod
    def from_gguf(cls, src: Any, name: str) -> "PackedTensor":
        """Wrap a tensor of a ``GgufTensorSource(path, packed_quants=True)``; GGUF ne order (in, out) -> (out, in)."""
        info = next(t for t in src.list_tensors() if t.name == name)
        return cls(name, info.dtype, tuple(reversed(info.shape)), src.read_tensor_view(name))

    def row_slice(self, start: int, stop: int) -> "PackedTensor":
        """Rows ``[start, stop)`` as a new PackedTensor sharing the same bytes (no copy)."""
        if len(self.shape) != 2 or not (0 <= start < stop <= self.shape[0]):
            raise ValueError(f"bad row slice [{start}, {stop}) for shape {self.shape}")
        buf = np.frombuffer(self.raw, dtype=np.uint8)[start * self.row_bytes: stop * self.row_bytes]
        return PackedTensor(f"{self.name}[{start}:{stop}]", self.qtype, (stop - start, self.shape[1]), buf)


# ------------------------------------------------------------------ dispatcher
class IQuantDispatcher(QuantMatmulDispatcher):
    """Mixed-precision matmul over packed GGML weights (and, unchanged, the parent's float ``QuantTensor``s)."""

    CHUNK_ELEMENTS = 1 << 22  # decode at most ~4M weights at a time

    def __init__(self) -> None:
        super().__init__()
        self._decoders: Dict[str, Decoder] = dict(DEFAULT_DECODERS)
        self.pending: Dict[str, str] = dict(PENDING_REASON)

    # -- registration
    def register_decoder(self, qtype: str, fn: Decoder) -> None:
        qt = qtype.upper()
        if qt not in BLOCK_LAYOUT:
            raise ValueError(f"unknown quant type {qtype!r}")
        self._decoders[qt] = fn
        self.pending.pop(qt, None)

    def iquant_status(self) -> Dict[str, str]:
        return {t: ("live" if t in self._decoders else "pending: " + self.pending.get(t, "no decoder")) for t in I_QUANT_TYPES}

    def supported_packed_types(self) -> Tuple[str, ...]:
        return tuple(sorted(self._decoders))

    # -- execution
    def _decoder_for(self, w: PackedTensor) -> Decoder:
        qt = w.qtype.upper()
        if qt not in self._decoders:
            raise IQuantUnsupportedError(qt, w.name, self.pending.get(qt, "no decoder registered"))
        return self._decoders[qt]

    def dequantize(self, w: PackedTensor) -> np.ndarray:
        """Full float32 decode (diagnostics/tests; ``matmul`` does not use this)."""
        dec = self._decoder_for(w)
        return dec(w.raw, int(np.prod(w.shape))).reshape(w.shape).astype(np.float32)

    def matmul(self, x: Sequence[float], weight):  # type: ignore[override]
        if not isinstance(weight, PackedTensor):
            return super().matmul(x, weight)  # float QuantTensor path, behaviour unchanged
        if len(weight.shape) != 2:
            raise ValueError(f"{weight.name}: matmul needs a 2-D [out, in] weight, got {weight.shape}")
        qt = weight.qtype.upper()
        dec = self._decoder_for(weight)
        out_dim, in_dim = weight.shape
        xv = np.asarray(x, dtype=np.float32)
        if xv.shape[-1] != in_dim:
            raise ValueError(f"Input dim {xv.shape[-1]} != weight in_dim {in_dim} for {weight.name}")
        raw = np.frombuffer(weight.raw, dtype=np.uint8)
        rb = weight.row_bytes
        rows_per_chunk = max(1, self.CHUNK_ELEMENTS // in_dim)
        y = np.empty(xv.shape[:-1] + (out_dim,), dtype=np.float32)
        for r0 in range(0, out_dim, rows_per_chunk):
            r1 = min(out_dim, r0 + rows_per_chunk)
            w_chunk = dec(raw[r0 * rb: r1 * rb], (r1 - r0) * in_dim).reshape(r1 - r0, in_dim)
            y[..., r0:r1] = xv @ w_chunk.T
        self.dispatch_counts[qt] = self.dispatch_counts.get(qt, 0) + 1
        return y

    def rms_norm(self, x, norm_weight, eps: float = 1e-5):  # type: ignore[override]
        if not isinstance(norm_weight, PackedTensor):
            return super().rms_norm(x, norm_weight, eps)
        if norm_weight.qtype.upper() not in ("F32", "F16", "BF16"):
            raise ValueError(f"Norm weight must be float, got {norm_weight.qtype}")
        w = self.dequantize(norm_weight).reshape(-1)
        xv = np.asarray(x, dtype=np.float32)
        inv = 1.0 / np.sqrt(np.mean(xv * xv, axis=-1, keepdims=True) + eps)
        qt = norm_weight.qtype.upper()
        self.dispatch_counts[qt] = self.dispatch_counts.get(qt, 0) + 1
        return xv * inv * w

    def mixed_layer(self, x, norm: PackedTensor, weights: Sequence[PackedTensor], eps: float = 1e-5) -> np.ndarray:
        """rms-norm then a chain of matmuls through ``weights`` (each may use a different quant type)."""
        h = self.rms_norm(x, norm, eps)
        for w in weights:
            h = self.matmul(h, w)
        return h
