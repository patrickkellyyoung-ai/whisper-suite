"""GGUF Q8_0 block unpacker and vectorised float32 dequantiser (ATLAS3-008).

GGUF stores Q8_0 tensors as a sequence of 34-byte blocks. Each block holds
32 weights: a little-endian float16 scale ``d`` followed by 32 signed int8
quants ``q``. The dequantised weight is ``w = d * q``.

``unpack_blocks`` views the raw bytes as a structured array without copying
the quants, validating that the byte length is an exact multiple of 34.
``dequantize_q8_0`` returns a flat float32 array, and ``dequantize_q8_0_rows``
reshapes it to ``(rows, cols)`` when ``cols`` is a multiple of 32, as GGUF
requires for Q8_0 tensors.
"""

from __future__ import annotations

import numpy as np

QK8_0 = 32                 # weights per block
BLOCK_BYTES = 2 + QK8_0    # fp16 scale + 32 int8 quants = 34

_BLOCK_DTYPE = np.dtype([("d", "<f2"), ("qs", "i1", (QK8_0,))])
assert _BLOCK_DTYPE.itemsize == BLOCK_BYTES


class Q8Error(ValueError):
    """Raised when a Q8_0 buffer or shape is malformed."""


def unpack_blocks(raw: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    """Return a structured ``(n_blocks,)`` view with fields ``d`` and ``qs``."""
    buf = np.frombuffer(raw, dtype=np.uint8) if not isinstance(raw, np.ndarray) else raw.view(np.uint8).reshape(-1)
    if buf.size % BLOCK_BYTES != 0:
        raise Q8Error(f"Q8_0 buffer of {buf.size} bytes is not a multiple of {BLOCK_BYTES}")
    return buf.view(_BLOCK_DTYPE)


def dequantize_q8_0(raw: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    """Dequantise a Q8_0 buffer to a flat float32 array of ``n_blocks * 32`` weights."""
    blocks = unpack_blocks(raw)
    scales = blocks["d"].astype(np.float32)[:, None]
    quants = blocks["qs"].astype(np.float32)
    return (scales * quants).reshape(-1)


def dequantize_q8_0_rows(raw: bytes | bytearray | memoryview | np.ndarray,
                         rows: int, cols: int) -> np.ndarray:
    """Dequantise and reshape to ``(rows, cols)``. ``cols`` must be a multiple of 32."""
    if rows <= 0 or cols <= 0:
        raise Q8Error("rows and cols must be positive")
    if cols % QK8_0 != 0:
        raise Q8Error(f"cols={cols} is not a multiple of {QK8_0}")
    flat = dequantize_q8_0(raw)
    if flat.size != rows * cols:
        raise Q8Error(f"buffer holds {flat.size} weights, expected {rows * cols}")
    return flat.reshape(rows, cols)


def quantize_q8_0(weights: np.ndarray) -> bytes:
    """Reference encoder used to build test fixtures. Input length must be a multiple of 32."""
    w = np.asarray(weights, dtype=np.float32).reshape(-1)
    if w.size % QK8_0 != 0:
        raise Q8Error(f"weight count {w.size} is not a multiple of {QK8_0}")
    blocks = w.reshape(-1, QK8_0)
    amax = np.abs(blocks).max(axis=1)
    scale = np.where(amax > 0, amax / 127.0, 0.0).astype(np.float16)
    safe = np.where(scale.astype(np.float32) > 0, scale.astype(np.float32), 1.0)
    quants = np.clip(np.round(blocks / safe[:, None]), -128, 127).astype(np.int8)
    out = np.empty(blocks.shape[0], dtype=_BLOCK_DTYPE)
    out["d"] = scale
    out["qs"] = quants
    return out.tobytes()
