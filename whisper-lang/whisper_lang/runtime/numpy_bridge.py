"""WHISP-404: NumPy array <-> `std.tensor` zero-copy buffer interop.

An explicit-policy layer over the v1 ``Tensor`` buffer sharing: a
C-contiguous ``float64`` NumPy array wraps into a ``Tensor`` with no
copy (mutations are visible from both sides, and vice versa through
``to_numpy``), while dtype/layout mismatches follow caller-chosen
policies instead of v1's silent conversion — ``on_dtype="error"``
(default) refuses int32/float32 inputs, ``"cast"`` converts;
``on_layout="copy"`` (default) densifies non-contiguous views,
``"error"`` refuses them. Every conversion reports whether a copy
happened via :class:`InteropResult`. NumPy is imported lazily, so
importing this module never requires it.
"""
from __future__ import annotations

from dataclasses import dataclass

from whisper_lang.stdlib.tensor import Tensor


class NumpyBridgeError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class InteropResult:
    tensor: Tensor
    copied: bool
    source_dtype: str
    layout: str  # C-contiguous | non-contiguous | converted


def _np():
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - host dependent
        raise NumpyBridgeError(
            "NUMPY_MISSING", f"NumPy is not available on this host: {exc}") from exc
    return np


def from_numpy(array_like, *, on_dtype: str = "error",
               on_layout: str = "copy") -> InteropResult:
    """Wrap a NumPy array as a ``std.tensor`` Tensor under explicit policies."""
    if on_dtype not in ("error", "cast"):
        raise NumpyBridgeError("BAD_POLICY", f"on_dtype must be error|cast, got {on_dtype!r}")
    if on_layout not in ("error", "copy"):
        raise NumpyBridgeError("BAD_POLICY", f"on_layout must be error|copy, got {on_layout!r}")
    np = _np()
    arr = np.asarray(array_like)
    src_dtype = str(arr.dtype)
    copied = False
    layout = "C-contiguous" if arr.flags["C_CONTIGUOUS"] else "non-contiguous"
    if arr.dtype != np.float64:
        if on_dtype == "error":
            raise NumpyBridgeError(
                "DTYPE_MISMATCH",
                f"expected float64 for zero-copy interop, got {src_dtype} "
                f"(pass on_dtype='cast' to convert, which copies)")
        arr = arr.astype(np.float64)
        copied, layout = True, "converted"
    if not arr.flags["C_CONTIGUOUS"]:
        if on_layout == "error":
            raise NumpyBridgeError(
                "NON_CONTIGUOUS",
                "array is not C-contiguous; zero-copy wrap is impossible "
                "(pass on_layout='copy' to densify)")
        arr = np.ascontiguousarray(arr)
        copied = True
    # Flattened 1-D view: still shares memory, and v1's buffer wrapper
    # accepts 1-D 'd' views directly (multi-dim views cannot be cast).
    flat = arr.reshape(-1)
    tensor = Tensor._from_buffer(memoryview(flat), tuple(arr.shape), arr)
    return InteropResult(tensor, copied, src_dtype, layout)


def to_numpy(tensor: Tensor, *, copy: bool = False):
    """Tensor -> NumPy float64 array.

    ``copy=False`` (default) shares the tensor's memory: writes through
    the array are visible in the tensor and vice versa. ``copy=True``
    returns an independent array.
    """
    if not isinstance(tensor, Tensor):
        raise NumpyBridgeError(
            "BAD_TYPE", f"expected std.tensor Tensor, got {type(tensor).__name__}")
    arr = tensor.to_numpy()
    return arr.copy() if copy else arr


def shares_memory(a, b) -> bool:
    """True when two arrays/tensors overlap the same underlying bytes."""
    np = _np()
    arr_a = to_numpy(a) if isinstance(a, Tensor) else np.asarray(a)
    arr_b = to_numpy(b) if isinstance(b, Tensor) else np.asarray(b)
    if arr_a.size == 0 or arr_b.size == 0:
        return False
    return bool(np.shares_memory(arr_a, arr_b))


def buffer_info(value) -> dict:
    """Shape/strides/dtype/contiguity for a Tensor or NumPy array."""
    np = _np()
    if isinstance(value, Tensor):
        arr = value.to_numpy()
        return {"kind": "tensor", "shape": tuple(value.shape),
                "strides": tuple(int(s) for s in arr.strides),
                "dtype": str(arr.dtype), "nbytes": int(arr.nbytes),
                "c_contiguous": bool(arr.flags["C_CONTIGUOUS"])}
    arr = np.asarray(value)
    return {"kind": "ndarray", "shape": tuple(arr.shape),
            "strides": tuple(int(s) for s in arr.strides),
            "dtype": str(arr.dtype), "nbytes": int(arr.nbytes),
            "c_contiguous": bool(arr.flags["C_CONTIGUOUS"])}


def wrap_buffer(view, shape, *, dtype: str = "float64") -> InteropResult:
    """Wrap a flat ``memoryview``/``array`` buffer as a shaped Tensor.

    Zero-copy: the view itself is retained, so writes through the
    original buffer are visible in the tensor.
    """
    np = _np()
    if dtype != "float64":
        raise NumpyBridgeError(
            "DTYPE_MISMATCH",
            f"std.tensor stores float64; cannot wrap {dtype!r} without a copy")
    mv = memoryview(view)
    dims = tuple(int(d) for d in shape)
    size = 1
    for d in dims:
        if d < 0:
            raise NumpyBridgeError("BAD_SHAPE", f"shape entries must be >= 0, got {dims}")
        size *= d
    if mv.nbytes < 8 * size:
        raise NumpyBridgeError(
            "BAD_SHAPE",
            f"buffer holds {mv.nbytes} bytes but shape {dims} needs {8 * size}")
    flat_mv = mv.reshape(-1) if mv.ndim != 1 else mv
    tensor = Tensor._from_buffer(flat_mv, dims, view)
    return InteropResult(tensor, False, "float64", "C-contiguous")


__all__ = [
    "NumpyBridgeError", "InteropResult", "from_numpy", "to_numpy",
    "shares_memory", "buffer_info", "wrap_buffer",
]
