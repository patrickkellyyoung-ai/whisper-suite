"""ATLAS-400: tied embedding & transposed output-head handler for GGUF.

Resolves the output projection for a model source, handling both cases:

* **Untied:** an explicit ``output.weight`` (GGUF) or ``lm_head.weight``
  (safetensors-style) tensor is used as the head.
* **Tied:** no explicit head exists, so the embedding matrix itself is the
  head — ``token_embd.weight`` (GGUF) or ``model.embed_tokens.weight``
  (safetensors-style) — applied transposed (``logits = h @ W.T``).

Weight dtypes are dequantized on load: F32/F16/BF16 by bit-cast decode and
Q4_K/Q6_K via the vectorized GGML-faithful dequantizers in
``atlas.quant.k_quants`` (ATLAS-319). Orientation is normalized to
``(vocab, hidden)``: a stored ``(hidden, vocab)`` matrix is transposed
(the GGUF tied-embedding convention); square matrices keep their stored
orientation unless ``transposed=True`` is passed explicitly.

``build_output_head(source)`` accepts any ``TensorSource``;
``resolve_output_tensor`` / ``dequantize_weight`` work on plain
``TensorInfo`` + raw bytes for testability without a full source.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from atlas.interfaces import TensorInfo, TensorSource
from atlas.quant.k_quants import dequantize as _k_dequantize

# Ordered candidate names: explicit head first, tied embedding last.
UNTIED_NAMES = ("output.weight", "lm_head.weight")
TIED_NAMES = ("token_embd.weight", "model.embed_tokens.weight")
ALL_CANDIDATES = UNTIED_NAMES + TIED_NAMES


def resolve_output_tensor(tensors: Iterable[TensorInfo]) -> tuple[TensorInfo, bool]:
    """Return ``(info, tied)`` for the output-head tensor among ``tensors``."""
    by_name = {t.name: t for t in tensors}
    for name in UNTIED_NAMES:
        if name in by_name:
            return by_name[name], False
    for name in TIED_NAMES:
        if name in by_name:
            return by_name[name], True
    raise ValueError(
        f"no output head or tied embedding tensor found; looked for {ALL_CANDIDATES}, "
        f"available: {sorted(by_name)[:8]}")


_K_BY_TYPE_ID = {12: "Q4_K", 14: "Q6_K"}


def _normalize_dtype(dtype: str) -> str:
    d = str(dtype).strip().upper()
    if d.startswith("TYPE"):
        try:
            tid = int(d[4:])
        except ValueError:
            return d
        return _K_BY_TYPE_ID.get(tid, d)
    return d


def dequantize_weight(raw: bytes | bytearray | memoryview, dtype: str,
                      shape: tuple[int, ...]) -> np.ndarray:
    """Decode raw tensor bytes to a float32 array of ``shape`` (row-major).

    Supports F32, F16, BF16 (bit-cast) and Q4_K/Q6_K (GGML block dequant via
    ATLAS-319). Quantized payloads may carry block padding; the result is
    trimmed to ``prod(shape)`` elements. Any other dtype raises ValueError.
    """
    dtype = _normalize_dtype(dtype)
    numel = 1
    for d in shape:
        numel *= int(d)
    buf = bytes(raw)
    if dtype == "F32":
        arr = np.frombuffer(buf, dtype="<f4").astype(np.float32)
    elif dtype == "F16":
        arr = np.frombuffer(buf, dtype="<f2").astype(np.float32)
    elif dtype == "BF16":
        bits = np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16
        arr = bits.view("<f4").astype(np.float32)
    elif dtype in ("Q4_K", "Q6_K"):
        arr = _k_dequantize(buf, dtype, backend="numpy")
    else:
        raise ValueError(f"unsupported output-head dtype {dtype!r}; "
                         "supported: F32, F16, BF16, Q4_K, Q6_K")
    if arr.size < numel:
        raise ValueError(f"tensor payload too small: {arr.size} floats for shape {shape}")
    return arr[:numel].reshape(tuple(int(d) for d in shape))


@dataclass
class OutputHead:
    """Resolved output projection: ``logits = hidden @ weight.T``."""

    weight: torch.Tensor  # float32, shape (vocab, hidden)
    tied: bool
    source_name: str
    dtype: str
    transposed: bool = False

    @property
    def vocab_size(self) -> int:
        return int(self.weight.shape[0])

    @property
    def hidden_size(self) -> int:
        return int(self.weight.shape[1])

    @torch.no_grad()
    def forward(self, hidden: Any) -> torch.Tensor:
        h = hidden if isinstance(hidden, torch.Tensor) else torch.tensor(
            hidden, dtype=torch.float32)
        h = h.to(device=self.weight.device, dtype=torch.float32)
        return h @ self.weight.T

    __call__ = forward


def _orient(weight: np.ndarray, *, tied: bool, transposed: bool | None,
            vocab: int | None, hidden: int | None) -> tuple[np.ndarray, bool]:
    """Normalize a decoded matrix to (vocab, hidden); report if transposed."""
    if weight.ndim != 2:
        raise ValueError(f"output weight must be 2D, got shape {weight.shape}")
    rows, cols = weight.shape
    if transposed is not None:
        return (weight.T.copy() if transposed else weight), bool(transposed)
    # Auto: a (hidden, vocab) stored matrix (GGUF tied convention) transposes.
    if vocab is not None and hidden is not None and (rows, cols) == (hidden, vocab) \
            and (rows, cols) != (vocab, hidden):
        return weight.T.copy(), True
    return weight, False


def build_output_head(source: TensorSource, *, vocab: int | None = None,
                      hidden: int | None = None, transposed: bool | None = None,
                      device: str = "cpu") -> OutputHead:
    """Build an OutputHead from any TensorSource (GGUF or safetensors)."""
    info, tied = resolve_output_tensor(source.list_tensors())
    raw = bytes(source.read_tensor_view(info.name))
    # GGUFSource (test_cpu_q8_golden) reports dims reversed (ggml ne order);
    # the on-disk bytes are C-order (out, in), so reverse back — the same
    # correction TorchCudaModel applies (ATLAS-130). Sources without a
    # data_start attribute already report row-major shapes.
    decode_shape = (tuple(reversed(info.shape)) if hasattr(source, "data_start")
                    else tuple(info.shape))
    arr = dequantize_weight(raw, info.dtype, decode_shape)
    arr, did_transpose = _orient(arr, tied=tied, transposed=transposed,
                                  vocab=vocab, hidden=hidden)
    weight = torch.from_numpy(np.ascontiguousarray(arr)).to(
        device=device, dtype=torch.float32)
    return OutputHead(weight=weight, tied=tied, source_name=info.name,
                      dtype=str(info.dtype), transposed=did_transpose)


def head_from_bytes(raw: bytes, dtype: str, shape: tuple[int, ...], *,
                    tied: bool, transposed: bool | None = None,
                    vocab: int | None = None, hidden: int | None = None,
                    source_name: str = "output.weight",
                    device: str = "cpu") -> OutputHead:
    """Build an OutputHead from raw tensor bytes (no TensorSource needed)."""
    arr = dequantize_weight(raw, dtype, tuple(shape))
    arr, did_transpose = _orient(arr, tied=tied, transposed=transposed,
                                  vocab=vocab, hidden=hidden)
    weight = torch.from_numpy(np.ascontiguousarray(arr)).to(
        device=device, dtype=torch.float32)
    return OutputHead(weight=weight, tied=tied, source_name=source_name,
                      dtype=str(dtype), transposed=did_transpose)
