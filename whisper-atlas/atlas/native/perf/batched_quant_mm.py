"""Batched Q4_K / Q8_0 matmul dispatcher for N > 1 active requests (ATLAS3-128).

A ``QuantMatrix`` is a weight matrix ``(rows, cols)`` stored in GGUF Q8_0 or
Q4_K blocks. Dequantisation reuses the project's decoders (``q8_0_unpack`` and
``q4k_unpack`` in ``atlas/native/gguf``), so the numerics match the rest of the
native stack.

``dispatch(W, X)`` computes ``X @ W.T`` for a batch ``X`` of shape ``(N, cols)``:

* one request (N = 1) runs as a matvec;
* N requests up to ``max_batch`` run as one GEMM;
* larger batches are split into ``max_batch`` chunks, and a trailing single
  request runs as a matvec.

``plan(N, max_batch)`` reports the path chosen for each chunk, so the policy can
be tested directly. ``batch_requests`` stacks per-request vectors, dispatches
them once, and returns the results in request order.

Scope: this is the CPU reference dispatcher. It is not a batched GPU kernel;
the per-request CUDA kernels in ``gguf/`` are unchanged.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Sequence

import numpy as np

GGUF_DIR = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\native\gguf"
if GGUF_DIR not in sys.path:
    sys.path.insert(0, GGUF_DIR)

import q4k_unpack as q4  # noqa: E402
import q8_0_unpack as q8  # noqa: E402

KINDS = {"q8_0": q8.QK8_0, "q4_k": q4.BLOCK_WEIGHTS}
MAX_BATCH_DEFAULT = 8


class DispatchError(ValueError):
    """Raised for bad shapes, unsupported kinds or invalid batch sizes."""


@dataclass(frozen=True)
class QuantMatrix:
    kind: str
    rows: int
    cols: int
    weights: np.ndarray   # dequantised float32 (rows, cols)

    @classmethod
    def from_bytes(cls, kind: str, raw: bytes, rows: int, cols: int) -> "QuantMatrix":
        if kind not in KINDS:
            raise DispatchError(f"unsupported kind {kind!r}")
        if rows <= 0 or cols <= 0:
            raise DispatchError("rows and cols must be positive")
        block = KINDS[kind]
        if cols % block:
            raise DispatchError(f"cols={cols} must be a multiple of {block} for {kind}")
        if kind == "q8_0":
            w = q8.dequantize_q8_0_rows(raw, rows, cols)
        else:
            n_blocks = rows * cols // block
            w = q4.unpack_q4k(raw, n_blocks).reshape(rows, cols)
        return cls(kind, rows, cols, np.ascontiguousarray(w, dtype=np.float32))


def plan(n: int, max_batch: int = MAX_BATCH_DEFAULT) -> list[tuple[str, int]]:
    """Return ``[(path, size), ...]`` covering ``n`` requests in order."""
    if n < 0:
        raise DispatchError("request count must be non-negative")
    if max_batch < 1:
        raise DispatchError("max_batch must be at least 1")
    out: list[tuple[str, int]] = []
    left = n
    while left > 0:
        size = min(max_batch, left)
        out.append(("matvec" if size == 1 else "gemm", size))
        left -= size
    return out


def dispatch(W: QuantMatrix, X, max_batch: int = MAX_BATCH_DEFAULT) -> np.ndarray:
    """Compute ``X @ W.T`` for X of shape (N, cols) or (cols,). Returns (N, rows) float32."""
    x = np.asarray(X, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[1] != W.cols:
        raise DispatchError(f"X must have shape (N, {W.cols}), got {x.shape}")
    n = x.shape[0]
    out = np.empty((n, W.rows), dtype=np.float32)
    start = 0
    for path, size in plan(n, max_batch):
        chunk = x[start:start + size]
        if path == "matvec":
            out[start] = W.weights @ chunk[0]
        else:
            out[start:start + size] = chunk @ W.weights.T
        start += size
    return out


def batch_requests(W: QuantMatrix, vectors: Sequence, max_batch: int = MAX_BATCH_DEFAULT) -> list[np.ndarray]:
    """Dispatch one vector per request in a single batched call; results in request order."""
    if len(vectors) == 0:
        return []
    stacked = np.stack([np.asarray(v, dtype=np.float32).reshape(-1) for v in vectors])
    res = dispatch(W, stacked, max_batch=max_batch)
    return [res[i] for i in range(res.shape[0])]
