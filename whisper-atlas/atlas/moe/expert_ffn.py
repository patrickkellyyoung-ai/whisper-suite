"""Single-expert gated FFN executed from packed quantized bytes (ATLAS-364).

One MoE expert is ``down( act(gate(x)) * up(x) )`` where ``gate``/``up`` are
``[ff, d]`` and ``down`` is ``[d, ff]`` matrices that live in a GGUF file as
GGML blocks. :class:`ExpertFFN` runs that FFN **directly from the packed byte
slices** (the zero-copy views produced by :mod:`atlas.moe.expert_slice`):

* each weight matrix is decoded ``chunk_rows`` output rows at a time, used for
  one matmul and dropped - a full dense ``float32`` copy of a projection is
  never built, so peak extra memory is ``chunk_rows * in_features * 4`` bytes;
* decoding is bit-exact with ggml's C reference: Q5_0/Q5_1/Q8_0 and the
  K-quants go through :mod:`atlas.quant.k_quants`; F32/F16/BF16/Q4_0/Q4_1 are
  decoded here from their documented block layouts;
* activation is selectable (``silu`` = SwiGLU as in Mixtral/Qwen/DeepSeek,
  ``gelu_tanh`` = GeGLU as in Gemma, ``relu``); optional per-projection biases
  cover gate-bias models such as GPT-OSS.

Unsupported dtypes, shape disagreements between the three projections,
non-float inputs and wrong feature sizes raise :class:`ExpertFFNError` naming
the problem; nothing is padded, truncated or guessed.

Pass token for the self-check: ``ATLAS-364 PASS``.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any, Optional, Union

import numpy as np

from atlas.quant import k_quants
from atlas.quant.ggml_types import GgmlType, GgmlTypeError, get_type

__all__ = [
    "ExpertFFNError",
    "ExpertWeights",
    "ExpertFFN",
    "SUPPORTED_TYPES",
    "ACTIVATIONS",
    "dequantize_rows",
    "main",
]

PASS_TOKEN = "ATLAS-364 PASS"
F32 = np.float32
DEFAULT_CHUNK_ROWS = 128


class ExpertFFNError(ValueError):
    """The expert FFN cannot be built or applied as requested."""

    code = "INVALID_EXPERT_FFN"
    subsystem = "MOE"

    def __init__(self, message: str, *, field: str = "ffn"):
        self.field = field
        super().__init__(message)


# ----------------------------------------------------------------------- decoders
def _f16(raw: np.ndarray, lo: int) -> np.ndarray:
    return raw[:, lo:lo + 2].copy().view(np.float16).astype(F32).reshape(-1, 1)


def _dec_f32(raw: np.ndarray) -> np.ndarray:
    return raw.reshape(-1, 4).copy().view(F32).reshape(-1)


def _dec_f16(raw: np.ndarray) -> np.ndarray:
    return raw.reshape(-1, 2).copy().view(np.float16).astype(F32).reshape(-1)


def _dec_bf16(raw: np.ndarray) -> np.ndarray:
    bits = raw.reshape(-1, 2).copy().view(np.uint16).astype(np.uint32) << 16
    return bits.view(F32).reshape(-1)


def _dec_q4_0(raw: np.ndarray) -> np.ndarray:
    """18 B / 32: f16 d | u8 qs[16];  y[j] = ((qs[j] & 15) - 8) * d, y[j+16] = ((qs[j] >> 4) - 8) * d."""
    blocks = raw.reshape(-1, 18)
    d = _f16(blocks, 0)
    qs = blocks[:, 2:]
    lo = (qs & 0x0F).astype(F32) - F32(8)
    hi = (qs >> 4).astype(F32) - F32(8)
    return (np.concatenate([lo, hi], axis=1) * d).reshape(-1)


def _dec_q4_1(raw: np.ndarray) -> np.ndarray:
    """20 B / 32: f16 d | f16 m | u8 qs[16];  y = q * d + m (low nibbles first, then high)."""
    blocks = raw.reshape(-1, 20)
    d, m = _f16(blocks, 0), _f16(blocks, 2)
    qs = blocks[:, 4:]
    q = np.concatenate([(qs & 0x0F), (qs >> 4)], axis=1).astype(F32)
    return (q * d + m).reshape(-1)


def _via_kquants(name: str):
    def decode(raw: np.ndarray) -> np.ndarray:
        return k_quants.dequantize(raw, name)
    return decode


_DECODERS = {"F32": _dec_f32, "F16": _dec_f16, "BF16": _dec_bf16, "Q4_0": _dec_q4_0, "Q4_1": _dec_q4_1}
for _name in k_quants.SPECS:
    _DECODERS[_name] = _via_kquants(_name)
SUPPORTED_TYPES = tuple(sorted(_DECODERS))


def dequantize_rows(buf: Any, ggml_type: Union[int, str, GgmlType], in_features: int, row_start: int, row_stop: int) -> np.ndarray:
    """Decode rows ``[row_start, row_stop)`` of a packed ``[out, in]`` matrix to float32 ``[rows, in]``."""
    gt = ggml_type if isinstance(ggml_type, GgmlType) else get_type(ggml_type)
    if gt.name not in _DECODERS:
        raise ExpertFFNError(f"dtype {gt.name} is not supported for expert FFN execution "
                             f"(supported: {', '.join(SUPPORTED_TYPES)})", field="ggml_type")
    try:
        row_bytes = gt.row_size(in_features)
    except GgmlTypeError as exc:
        raise ExpertFFNError(str(exc), field="in_features") from exc
    raw_all = np.frombuffer(buf, dtype=np.uint8)
    if row_start < 0 or row_stop < row_start or (row_stop * row_bytes) > raw_all.size:
        raise ExpertFFNError(f"rows [{row_start}, {row_stop}) are outside the {raw_all.size // row_bytes}-row matrix",
                             field="rows")
    raw = raw_all[row_start * row_bytes:row_stop * row_bytes]
    if raw.size == 0:
        return np.empty((0, in_features), dtype=F32)
    return _DECODERS[gt.name](raw).reshape(row_stop - row_start, in_features)


# ------------------------------------------------------------------- activations
def _silu(x: np.ndarray) -> np.ndarray:
    return x * (F32(0.5) * (np.tanh(F32(0.5) * x) + F32(1)))   # == x * sigmoid(x), overflow-free


def _gelu_tanh(x: np.ndarray) -> np.ndarray:
    c = F32(0.7978845608028654)  # sqrt(2/pi)
    return F32(0.5) * x * (F32(1) + np.tanh(c * (x + F32(0.044715) * x * x * x)))


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, F32(0))


ACTIVATIONS = {"silu": _silu, "gelu_tanh": _gelu_tanh, "relu": _relu}


# ------------------------------------------------------------------------ weights
@dataclass(frozen=True)
class ExpertWeights:
    """One packed projection: bytes + dtype + ``[out, in]`` geometry (+ optional bias)."""

    data: Any
    ggml_type: GgmlType
    out_features: int
    in_features: int
    bias: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        for name in ("out_features", "in_features"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                raise ExpertFFNError(f"{name} must be a positive integer, got {v!r}", field=name)
        if self.ggml_type.name not in _DECODERS:
            raise ExpertFFNError(f"dtype {self.ggml_type.name} is not supported for expert FFN execution "
                                 f"(supported: {', '.join(SUPPORTED_TYPES)})", field="ggml_type")
        try:
            need = self.out_features * self.ggml_type.row_size(self.in_features)
        except GgmlTypeError as exc:
            raise ExpertFFNError(str(exc), field="in_features") from exc
        have = memoryview(self.data).nbytes
        if have != need:
            raise ExpertFFNError(f"packed data is {have} bytes but {self.out_features}x{self.in_features} "
                                 f"{self.ggml_type.name} needs {need}", field="data")
        if self.bias is not None:
            b = np.asarray(self.bias)
            if b.shape != (self.out_features,) or not np.issubdtype(b.dtype, np.floating):
                raise ExpertFFNError(f"bias must be a float vector of length {self.out_features}, got "
                                     f"{b.dtype} {b.shape}", field="bias")

    @classmethod
    def make(cls, data: Any, ggml_type: Union[int, str, GgmlType], out_features: int, in_features: int,
             bias: Any = None) -> "ExpertWeights":
        try:
            gt = ggml_type if isinstance(ggml_type, GgmlType) else get_type(ggml_type)
        except GgmlTypeError as exc:
            raise ExpertFFNError(str(exc), field="ggml_type") from exc
        return cls(data, gt, out_features, in_features, None if bias is None else np.asarray(bias, dtype=F32))


class ExpertFFN:
    """``down( act(gate(x)) * up(x) )`` evaluated straight from packed weights."""

    def __init__(self, gate: ExpertWeights, up: ExpertWeights, down: ExpertWeights, *,
                 activation: str = "silu", chunk_rows: int = DEFAULT_CHUNK_ROWS):
        if activation not in ACTIVATIONS:
            raise ExpertFFNError(f"unknown activation {activation!r}; use one of {sorted(ACTIVATIONS)}",
                                 field="activation")
        if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1:
            raise ExpertFFNError(f"chunk_rows must be a positive integer, got {chunk_rows!r}", field="chunk_rows")
        if (gate.out_features, gate.in_features) != (up.out_features, up.in_features):
            raise ExpertFFNError(f"gate {gate.out_features}x{gate.in_features} and up "
                                 f"{up.out_features}x{up.in_features} must have the same shape", field="up")
        if (down.in_features, down.out_features) != (gate.out_features, gate.in_features):
            raise ExpertFFNError(f"down must map ff={gate.out_features} -> d={gate.in_features}, got "
                                 f"{down.in_features} -> {down.out_features}", field="down")
        self.gate, self.up, self.down = gate, up, down
        self.activation = activation
        self.chunk_rows = chunk_rows
        self.d_model = gate.in_features
        self.ff = gate.out_features

    @classmethod
    def from_slicers(cls, gate: Any, up: Any, down: Any, expert: int, **kwargs: Any) -> "ExpertFFN":
        """Build from three :class:`~atlas.moe.expert_slice.ExpertSlicer` objects (zero-copy views)."""
        parts = []
        for sl in (gate, up, down):
            parts.append(ExpertWeights(sl.view(expert), sl.ggml_type, sl.out_features, sl.in_features))
        return cls(*parts, **kwargs)

    # ------------------------------------------------------------------ compute
    def _matmul(self, x: np.ndarray, w: ExpertWeights) -> np.ndarray:
        """``x [T, in] @ W[out, in].T`` decoding ``chunk_rows`` rows at a time."""
        out = np.empty((x.shape[0], w.out_features), dtype=F32)
        for r0 in range(0, w.out_features, self.chunk_rows):
            r1 = min(r0 + self.chunk_rows, w.out_features)
            out[:, r0:r1] = x @ dequantize_rows(w.data, w.ggml_type, w.in_features, r0, r1).T
        if w.bias is not None:
            out += np.asarray(w.bias, dtype=F32)
        return out

    def forward(self, x: Any) -> np.ndarray:
        """Apply the expert to ``x`` of shape ``[d]`` or ``[tokens, d]``; returns float32, same rank."""
        arr = np.asarray(x)
        if not np.issubdtype(arr.dtype, np.floating):
            raise ExpertFFNError(f"input must be a floating-point array, got {arr.dtype}", field="x")
        if arr.ndim not in (1, 2) or arr.shape[-1] != self.d_model:
            raise ExpertFFNError(f"input must have shape [d] or [tokens, d] with d={self.d_model}, got {arr.shape}",
                                 field="x")
        single = arr.ndim == 1
        xs = np.ascontiguousarray(arr.reshape(-1, self.d_model), dtype=F32)
        if xs.shape[0] == 0:
            return np.empty(arr.shape, dtype=F32)
        hidden = ACTIVATIONS[self.activation](self._matmul(xs, self.gate)) * self._matmul(xs, self.up)
        y = self._matmul(hidden, self.down)
        return y[0] if single else y

    __call__ = forward

    def describe(self) -> dict:
        return {"d_model": self.d_model, "ff": self.ff, "activation": self.activation,
                "types": {"gate": self.gate.ggml_type.name, "up": self.up.ggml_type.name,
                          "down": self.down.ggml_type.name},
                "chunk_rows": self.chunk_rows,
                "packed_bytes": sum(memoryview(w.data).nbytes for w in (self.gate, self.up, self.down))}


# --------------------------------------------------------------------------- CLI
def main(argv: Optional[list] = None) -> int:
    """Self-check: Q8_0 expert FFN == dense float64 reference built from the same decoded weights."""
    rng = np.random.default_rng(364)
    d, ff = 64, 96

    def pack_q8(w: np.ndarray) -> bytes:
        blocks = w.reshape(-1, 32)
        scale = np.abs(blocks).max(axis=1, keepdims=True) / 127.0
        scale[scale == 0] = 1.0
        q = np.clip(np.rint(blocks / scale), -127, 127).astype(np.int8)
        d16 = scale.astype(np.float16)
        return b"".join(d16[i].tobytes() + q[i].tobytes() for i in range(len(blocks)))

    wg, wu, wd = (rng.standard_normal((ff, d)) * 0.3, rng.standard_normal((ff, d)) * 0.3,
                  rng.standard_normal((d, ff)) * 0.3)
    wg[0, :32] = 0.0  # an all-zero block must decode to zeros, not NaN
    mk = lambda w, o, i: ExpertWeights.make(pack_q8(w.astype(F32)), "Q8_0", o, i)  # noqa: E731
    ffn = ExpertFFN(mk(wg, ff, d), mk(wu, ff, d), mk(wd, d, ff), chunk_rows=16)
    x = rng.standard_normal((3, d)).astype(F32)
    silu64 = lambda g: g / (1 + np.exp(-g))  # noqa: E731

    def dense(mats):
        g = x.astype(np.float64) @ mats[0].T
        return (silu64(g) * (x.astype(np.float64) @ mats[1].T)) @ mats[2].T

    decoded = [dequantize_rows(w.data, "Q8_0", w.in_features, 0, w.out_features).astype(np.float64)
               for w in (ffn.gate, ffn.up, ffn.down)]
    got = ffn.forward(x)
    ref = dense(decoded)                       # same decoded weights: isolates the FFN arithmetic
    truth = dense([wg, wu, wd])                # original floats: proves the quantised weights decode correctly
    err = float(np.abs(got - ref).max())
    quant_rel = float(np.abs(got - truth).max() / np.abs(truth).max())
    print(f"max abs error vs dense reference: {err:.3e}")
    print(f"max relative deviation from the float model (Q8_0 quantisation): {quant_rel:.3%}")
    if not np.isfinite(got).all() or np.abs(ref).max() < 1e-3 or err > 1e-3 or quant_rel > 0.02:
        return 1
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
