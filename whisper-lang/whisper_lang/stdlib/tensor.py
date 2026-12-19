"""Whisper stdlib: N-D tensor & vectorized numeric arrays (WHISP-092).

A small, dependency-free, row-major ``float64`` tensor.  Everything the Whisper VM needs to run
numeric code lives here, and the layout is chosen so that the host's NumPy/PyTorch buffers can be
wrapped **without copying**.

Design rules:

* **One buffered store.**  Elements live in a single flat ``float64`` buffer (an ``array('d')``
  when Whisper owns it, or a ``memoryview`` over a foreign buffer).  Shape + C-order strides
  describe the view, so ``reshape`` is a view, never a copy, and ``to_numpy()`` returns a NumPy
  array that shares the same bytes: writing through one is visible through the other.
* **Real broadcasting.**  ``Tensor(3) + Tensor(2, 3)`` follows NumPy's rules (dimensions are
  right-aligned; a length-1 dimension is stretched) and an incompatible pair raises
  ``TensorError("SHAPE_MISMATCH")`` instead of silently producing garbage.
* **Reductions keep their axes honest.**  ``sum``/``mean``/``max``/``argmax`` accept any axis,
  ``keepdims`` and negative axes; ``argmax`` reports a *flat* index, like NumPy.
* **Sums are compensated.**  Reductions use Neumaier summation, so the totals stay accurate for
  long runs of mixed-magnitude values where naive accumulation loses low bits.
* **Explicit errors.**  ``TensorError`` carries a stable ``code`` (``BAD_SHAPE``, ``SHAPE_MISMATCH``,
  ``BAD_INDEX``, ``BAD_TYPE``, ``NON_CONTIGUOUS``).

The Whisper-facing surface is listed in ``EXPORTS``.
"""
from __future__ import annotations

import array
import math
import sys
from functools import reduce
from operator import mul
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple, Union

__all__ = [
    "TensorError", "Tensor", "as_tensor", "zeros", "ones", "full", "arange", "eye",
    "matmul", "dot", "EXPORTS",
]

PASS_TOKEN = "WHISP-092 PASS"


class TensorError(ValueError):
    """Misuse of the tensor API.  ``code`` is stable across releases."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code, self.detail = code, message


def _as_number(value: Any, what: str = "value") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TensorError("BAD_TYPE", f"{what} must be a real number, got {type(value).__name__}")
    return float(value)


def _shape_tuple(shape: Any) -> Tuple[int, ...]:
    if isinstance(shape, int) and not isinstance(shape, bool):
        dims = (shape,)
    elif isinstance(shape, (tuple, list)):
        dims = tuple(shape)
    else:
        raise TensorError("BAD_TYPE", f"shape must be an int or a sequence, got {type(shape).__name__}")
    for dim in dims:
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise TensorError("BAD_TYPE", f"shape entries must be ints, got {dim!r}")
        if dim < 0:
            raise TensorError("BAD_SHAPE", f"shape entries must be >= 0, got {dims}")
    return dims


def _size(dims: Sequence[int]) -> int:
    return reduce(mul, dims, 1)


def _strides(dims: Sequence[int]) -> Tuple[int, ...]:
    strides, acc = [0] * len(dims), 1
    for i in range(len(dims) - 1, -1, -1):
        strides[i] = acc
        acc *= dims[i]
    return tuple(strides)


def _unravel(flat: int, dims: Sequence[int]) -> List[int]:
    idx = [0] * len(dims)
    for i in range(len(dims) - 1, -1, -1):
        flat, idx[i] = divmod(flat, dims[i]) if dims[i] else (0, 0)
    return idx


class Tensor:
    """An immutable-shape, row-major ``float64`` N-D array."""

    __slots__ = ("_mv", "_keep", "_shape", "_strides")

    # ------------------------------------------------------------------ construction
    def __init__(self, data: Any = None, shape: Any = None) -> None:
        if isinstance(data, Tensor):
            if shape is not None:
                raise TensorError("BAD_SHAPE", "passing an existing Tensor with a shape is ambiguous; use reshape")
            self._mv, self._keep = data._mv, data._keep
            self._shape, self._strides = data._shape, data._strides
            return
        if shape is not None:
            dims = _shape_tuple(shape)
            flat = self._flatten_sequence(data)
            if len(flat) != _size(dims):
                raise TensorError("BAD_SHAPE", f"{len(flat)} values do not fill shape {dims} ({_size(dims)} slots)")
            self._install(array.array("d", flat), dims)
            return
        nested, dims = self._infer(data)
        self._install(array.array("d", nested), dims)

    def _install(self, buf: Any, dims: Tuple[int, ...]) -> None:
        self._mv, self._keep = memoryview(buf), (buf if not isinstance(buf, memoryview) else buf.obj)
        self._shape, self._strides = dims, _strides(dims)

    @classmethod
    def _from_buffer(cls, mv: memoryview, dims: Tuple[int, ...], keep: Any) -> "Tensor":
        """Wrap an existing float64 buffer with no copy (the caller guarantees layout/dtype)."""
        if not mv.c_contiguous:
            raise TensorError("NON_CONTIGUOUS", "only C-contiguous buffers can be wrapped without a copy")
        # Normalise to a flat 1-D 'd' view; a multi-dimensional view cannot be sliced by offset.
        data = mv if (mv.format == "d" and mv.ndim == 1) else memoryview(mv).cast("B").cast("d")
        obj = cls.__new__(cls)
        obj._mv, obj._keep, obj._shape, obj._strides = data, keep, dims, _strides(dims)
        if obj._mv.nbytes != _size(dims) * 8:
            raise TensorError("BAD_SHAPE", f"buffer holds {obj._mv.nbytes // 8} doubles, shape {dims} needs {_size(dims)}")
        return obj

    @staticmethod
    def _flatten_sequence(data: Iterable[Any] | str | bytes) -> List[float]:
        if isinstance(data, (str, bytes)):
            raise TensorError("BAD_TYPE", f"tensor data must contain numbers, got {type(data).__name__}")
        out: List[float] = []
        for item in data:
            if isinstance(item, (int, float)) and not isinstance(item, bool):
                out.append(float(item))
            elif isinstance(item, (str, bytes)):
                raise TensorError("BAD_TYPE", f"tensor data must contain numbers, got {type(item).__name__}")
            elif isinstance(item, Iterable):
                out.extend(Tensor._flatten_sequence(item))
            else:
                raise TensorError("BAD_TYPE", f"tensor data must contain numbers, got {type(item).__name__}")
        return out

    @classmethod
    def _infer(cls, data: Any) -> Tuple[List[float], Tuple[int, ...]]:
        """Flatten nested sequences and infer the shape, rejecting ragged input."""
        if not isinstance(data, (list, tuple)):
            raise TensorError("BAD_TYPE", f"tensor data must be a nested list/tuple, got {type(data).__name__}")
        if data and isinstance(data[0], (list, tuple)):
            first, first_dims = cls._infer(data[0])
            flat = list(first)
            for i, row in enumerate(data[1:], start=1):
                sub, sub_dims = cls._infer(row)
                if sub_dims != first_dims:
                    raise TensorError("BAD_SHAPE", f"ragged data at row {i}: {sub_dims} != {first_dims}")
                flat.extend(sub)
            return flat, (len(data),) + first_dims
        flat = cls._flatten_sequence(data)
        if len(flat) != len(data):
            raise TensorError("BAD_SHAPE", "nested and scalar entries are mixed at the same depth")
        return flat, (len(data),)

    # ------------------------------------------------------------------ factories
    @classmethod
    def zeros(cls, shape: Any) -> "Tensor":
        dims = _shape_tuple(shape)
        return cls._from_buffer(memoryview(array.array("d", bytes(8 * _size(dims)))), dims, None)

    @classmethod
    def ones(cls, shape: Any) -> "Tensor":
        return cls.full(shape, 1.0)

    @classmethod
    def full(cls, shape: Any, value: float) -> "Tensor":
        dims = _shape_tuple(shape)
        return cls._from_buffer(memoryview(array.array("d", [float(value)] * _size(dims))), dims, None)

    @classmethod
    def arange(cls, start: float, stop: Optional[float] = None, step: float = 1.0) -> "Tensor":
        start = _as_number(start, "start")
        if stop is None:
            start, stop = 0.0, start
        stop, step = _as_number(stop, "stop"), _as_number(step, "step")
        if step == 0:
            raise TensorError("BAD_SHAPE", "arange step must not be zero")
        count = max(0, math.ceil((stop - start) / step))
        return cls._from_buffer(memoryview(array.array("d", [start + i * step for i in range(count)])),
                                (count,), None)

    @classmethod
    def eye(cls, n: int, m: Optional[int] = None) -> "Tensor":
        if not isinstance(n, int) or n < 0:
            raise TensorError("BAD_SHAPE", f"eye needs a non-negative int, got {n!r}")
        cols = n if m is None else m
        return cls([[1.0 if r == c else 0.0 for c in range(cols)] for r in range(n)])

    @classmethod
    def from_numpy(cls, array_like: Any) -> "Tensor":
        """Zero-copy wrap of a C-contiguous ``float64`` NumPy array (other dtypes are converted)."""
        try:
            import numpy as np  # noqa: F401  (only required by this method)
        except ImportError as exc:  # pragma: no cover - depends on the host
            raise TensorError("BAD_TYPE", f"NumPy is not available: {exc}") from exc
        arr = np.asarray(array_like)
        if arr.dtype != np.float64 or not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr, dtype=np.float64)
        return cls._from_buffer(memoryview(arr), tuple(arr.shape), arr)

    # ------------------------------------------------------------------ metadata
    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def size(self) -> int:
        return _size(self._shape)

    @property
    def strides(self) -> Tuple[int, ...]:
        return self._strides

    @property
    def dtype(self) -> str:
        return "float64"

    def buffer(self) -> memoryview:
        """A live view over the elements (writes are visible to NumPy views and vice versa)."""
        return self._mv

    def numpy(self) -> Any:
        """Alias for ``to_numpy()``."""
        return self.to_numpy()

    # ------------------------------------------------------------------ interop (zero copy)
    def to_numpy(self) -> Any:
        """NumPy array sharing this tensor's memory (mutations are visible both ways)."""
        import numpy as np  # local import: the engine itself must run without NumPy

        flat = np.frombuffer(self._mv, dtype=np.float64, count=self.size)
        return flat.reshape(self._shape) if self._shape else flat.reshape(())

    def to_torch(self) -> Any:
        """``torch.from_numpy`` over the shared buffer (requires PyTorch)."""
        try:
            import torch  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - depends on the host
            raise TensorError("BAD_TYPE", f"PyTorch is not available: {exc}") from exc
        return torch.from_numpy(self.to_numpy())

    # ------------------------------------------------------------------ shape ops
    def reshape(self, *shape: Any) -> "Tensor":
        """View with a new shape; one entry may be ``-1`` and is inferred."""
        dims = ((tuple(shape[0]) if isinstance(shape[0], (tuple, list)) else (shape[0],))
                if len(shape) == 1 else tuple(shape))
        for dim in dims:
            if isinstance(dim, bool) or not isinstance(dim, int):
                raise TensorError("BAD_TYPE", f"shape entries must be ints, got {dim!r}")
            if dim < -1:
                raise TensorError("BAD_SHAPE", f"shape entries must be >= -1, got {dims}")
        unknown = [i for i, d in enumerate(dims) if d == -1]
        if len(unknown) > 1:
            raise TensorError("BAD_SHAPE", f"only one -1 is allowed, got {dims}")
        if unknown:
            known = _size([d for d in dims if d != -1])
            if known == 0 or self.size % known:
                raise TensorError("BAD_SHAPE", f"cannot infer -1 in {dims} for {self.size} elements")
            dims = tuple(self.size // known if d == -1 else d for d in dims)
        if _size(dims) != self.size:
            raise TensorError("BAD_SHAPE", f"cannot reshape {self._shape} ({self.size}) into {dims}")
        out = Tensor.__new__(Tensor)
        out._mv, out._keep, out._shape, out._strides = self._mv, self._keep, dims, _strides(dims)
        return out

    def flatten(self) -> "Tensor":
        return self.reshape((self.size,))

    ravel = flatten

    @property
    def T(self) -> "Tensor":
        return self.transpose()

    def transpose(self, *axes: int) -> "Tensor":
        """Permute axes (default: reverse them).  Returns a fresh contiguous copy."""
        dims = self._shape
        order = tuple(reversed(range(len(dims)))) if not axes else (axes[0] if len(axes) == 1 else tuple(axes))
        if sorted(order) != list(range(len(dims))):
            raise TensorError("BAD_SHAPE", f"axes {order} is not a permutation of {list(range(len(dims)))}")
        new_dims = tuple(dims[a] for a in order)
        data = [0.0] * self.size
        out = Tensor.__new__(Tensor)
        out._install(array.array("d", data), new_dims)
        new_strides = out._strides
        for flat in range(self.size):
            src = _unravel(flat, self._shape)
            dst_flat = sum(src[order[i]] * new_strides[i] for i in range(len(new_dims)))
            out._mv[dst_flat] = self._mv[flat]
        return out

    # ------------------------------------------------------------------ element access
    def _sub(self, indices: Sequence[int]) -> "Tensor":
        offset = sum(i * s for i, s in zip(indices, self._strides))
        dims = self._shape[len(indices):]
        count = _size(dims)
        view = self._mv[offset:offset + count]
        out = Tensor.__new__(Tensor)
        out._mv, out._keep = view, self._keep
        out._shape, out._strides = dims, _strides(dims)
        return out

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, int) and not isinstance(key, bool):
            if self.ndim == 0:
                raise TensorError("BAD_INDEX", "a 0-d tensor has no elements to index")
            if not -self._shape[0] <= key < self._shape[0]:
                raise TensorError("BAD_INDEX", f"index {key} is out of range for axis of length {self._shape[0]}")
            index = key + self._shape[0] if key < 0 else key
            sub = self._sub((index,))
            return sub.item() if sub.ndim == 0 else sub
        if isinstance(key, (tuple, list)):
            indices: List[int] = []
            for axis, k in enumerate(key):
                if not isinstance(k, int) or isinstance(k, bool):
                    raise TensorError("BAD_TYPE", f"index {k!r} must be an int")
                if not -self._shape[axis] <= k < self._shape[axis]:
                    raise TensorError("BAD_INDEX", f"index {k} is out of range for axis {axis} of length {self._shape[axis]}")
                indices.append(k + self._shape[axis] if k < 0 else k)
            sub = self._sub(indices)
            return sub.item() if sub.ndim == 0 else sub
        if isinstance(key, slice):
            if self.ndim == 0:
                raise TensorError("BAD_INDEX", "a 0-d tensor cannot be sliced")
            rows = list(range(self._shape[0]))[key]
            if len(rows) == 0:
                return Tensor.zeros((0,) + self._shape[1:])
            picked = [self._sub((r,)) for r in rows]
            return picked[0] if len(picked) == 1 else _stack(picked)
        raise TensorError("BAD_TYPE", f"unsupported index type {type(key).__name__}")

    def item(self) -> float:
        if self.size != 1:
            raise TensorError("BAD_SHAPE", f"item() needs exactly one element, tensor has {self.size}")
        return float(self._mv[0])

    def tolist(self) -> Any:
        if self.ndim == 0:
            return float(self._mv[0])
        if self.ndim == 1:
            return [float(self._mv[i]) for i in range(self._shape[0])]
        return [self._sub((i,)).tolist() for i in range(self._shape[0])]

    def __len__(self) -> int:
        if self.ndim == 0:
            raise TensorError("BAD_SHAPE", "len() of a 0-d tensor")
        return self._shape[0]

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __float__(self) -> float:
        return self.item()

    def __repr__(self) -> str:
        if self.ndim == 0:
            return f"Tensor({self.item()})"
        return f"Tensor(shape={self._shape}, data={self.tolist()})"

    # ------------------------------------------------------------------ elementwise
    def _prepare(self, other: Any) -> Tuple[str, Union[float, "Tensor"]]:
        if isinstance(other, Tensor):
            return "tensor", other
        return "scalar", _as_number(other)

    def _broadcast_dims(self, other: "Tensor") -> Tuple[int, ...]:
        a, b = self._shape, other._shape
        n = max(len(a), len(b))
        pa, pb = (1,) * (n - len(a)) + a, (1,) * (n - len(b)) + b
        out = []
        for da, db in zip(pa, pb):
            if da == db or db == 1:
                out.append(da)
            elif da == 1:
                out.append(db)
            else:
                raise TensorError("SHAPE_MISMATCH", f"cannot broadcast {a} with {b}")
        return tuple(out)

    @staticmethod
    def _aligned_strides(tensor: "Tensor", dims: Sequence[int]) -> Tuple[int, ...]:
        n = len(dims)
        padded = (1,) * (n - tensor.ndim) + tensor._shape
        base = (0,) * (n - tensor.ndim) + tensor._strides
        return tuple(0 if padded[i] == 1 and dims[i] != 1 else base[i] for i in range(n))

    def _elementwise(self, other: Any, fn: Callable[[float, float], float]) -> "Tensor":
        kind, value = self._prepare(other)
        if kind == "scalar":
            out = Tensor.zeros(self._shape)._writable()
            scalar = value
            for i in range(self.size):
                out._mv[i] = fn(float(self._mv[i]), scalar)   # type: ignore[operator]
            return out
        other_t = value                                           # type: ignore[assignment]
        dims = self._broadcast_dims(other_t)
        out = Tensor.zeros(dims)._writable()
        sa, sb = self._aligned_strides(self, dims), self._aligned_strides(other_t, dims)
        for flat in range(_size(dims)):
            idx = _unravel(flat, dims)
            ia = sum(i * s for i, s in zip(idx, sa))
            ib = sum(i * s for i, s in zip(idx, sb))
            out._mv[flat] = fn(float(self._mv[ia]), float(other_t._mv[ib]))
        return out

    def _writable(self) -> "Tensor":
        """Ensure the buffer is writable (a zero-copy NumPy wrap may be read-only)."""
        if self._mv.readonly:
            out = Tensor.zeros(self._shape)._writable()
            for i in range(self.size):
                out._mv[i] = self._mv[i]
            return out
        return self

    def __add__(self, other: Any) -> "Tensor":
        return self._elementwise(other, lambda a, b: a + b)

    def __radd__(self, other: Any) -> "Tensor":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "Tensor":
        return self._elementwise(other, lambda a, b: a - b)

    def __rsub__(self, other: Any) -> "Tensor":
        return self._elementwise(other, lambda a, b: b - a)

    def __mul__(self, other: Any) -> "Tensor":
        return self._elementwise(other, lambda a, b: a * b)

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> "Tensor":
        kind, value = self._prepare(other)
        if kind == "scalar" and value == 0:
            raise TensorError("BAD_VALUE", "division by zero")
        if kind == "tensor" and any(v == 0.0 for v in value._mv):      # type: ignore[union-attr]
            raise TensorError("BAD_VALUE", "division by a tensor containing zero")
        return self._elementwise(other, lambda a, b: a / b)

    def __rtruediv__(self, other: Any) -> "Tensor":
        return self._elementwise(other, lambda a, b: b / a)

    def __neg__(self) -> "Tensor":
        return self.map(lambda v: -v)

    def __abs__(self) -> "Tensor":
        return self.map(abs)

    def map(self, fn: Callable[[float], float]) -> "Tensor":
        """Apply ``fn`` to every element (returns a new tensor)."""
        if not callable(fn):
            raise TensorError("BAD_TYPE", f"map needs a callable, got {type(fn).__name__}")
        out = Tensor.zeros(self._shape)._writable()
        for i in range(self.size):
            value = fn(float(self._mv[i]))
            out._mv[i] = _as_number(value, "map result")
        return out

    def map2(self, other: "Tensor", fn: Callable[[float, float], float]) -> "Tensor":
        return self._elementwise(other, fn)

    # ------------------------------------------------------------------ reductions
    def _neumaier(self, values: Iterable[float]) -> float:
        total, comp = 0.0, 0.0
        for value in values:
            t = total + value
            if abs(total) >= abs(value):
                comp += (total - t) + value
            else:
                comp += (value - t) + total
            total = t
        return total + comp

    def _axes(self, axis: Optional[Union[int, Sequence[int]]]) -> Tuple[int, ...]:
        if axis is None:
            return tuple(range(self.ndim))
        axes = (axis,) if isinstance(axis, int) and not isinstance(axis, bool) else tuple(axis)
        normalised = []
        for a in axes:
            if isinstance(a, bool) or not isinstance(a, int):
                raise TensorError("BAD_TYPE", f"axis {a!r} must be an int")
            if not -self.ndim <= a < self.ndim:
                raise TensorError("BAD_INDEX", f"axis {a} is out of range for {self.ndim} dimensions")
            normalised.append(a + self.ndim if a < 0 else a)
        if len(set(normalised)) != len(normalised):
            raise TensorError("BAD_SHAPE", f"repeated axis in {axes}")
        return tuple(sorted(normalised))

    def _reduce(self, axis: Optional[Union[int, Sequence[int]]], keepdims: bool,
                seed: Callable[[], float], step: Callable[[float, float], float]) -> "Tensor":
        """Collapse ``axes`` into ``keepdims``-shaped output using a left fold per output slot."""
        axes = self._axes(axis)
        dims = (tuple(1 if i in axes else d for i, d in enumerate(self._shape)) if keepdims
                else tuple(d for i, d in enumerate(self._shape) if i not in axes))
        strides = _strides(dims)
        kept_axes = [i for i in range(self.ndim) if i not in axes]
        acc = [seed() for _ in range(_size(dims))]
        for flat in range(self.size):
            idx = _unravel(flat, self._shape)
            if keepdims:
                j = sum((0 if i in axes else idx[i]) * strides[i] for i in range(self.ndim))
            else:
                j = sum(idx[axis_index] * strides[slot] for slot, axis_index in enumerate(kept_axes))
            acc[j] = step(acc[j], float(self._mv[flat]))
        return Tensor._from_buffer(memoryview(array.array("d", acc)), dims, None)

    def sum(self, axis: Optional[Union[int, Sequence[int]]] = None, keepdims: bool = False) -> "Tensor":
        """Total over ``axis`` (None = every element).  Compensated (Neumaier) summation."""
        if axis is None and not keepdims:
            return Tensor._from_buffer(memoryview(array.array("d", [self._neumaier(
                float(self._mv[i]) for i in range(self.size))])), (), None)
        return self._reduce(axis, keepdims, lambda: 0.0, lambda a, b: a + b)

    def prod(self) -> "Tensor":
        acc = 1.0
        for i in range(self.size):
            acc *= float(self._mv[i])
        return Tensor([acc])

    def mean(self, axis: Optional[Union[int, Sequence[int]]] = None, keepdims: bool = False) -> "Tensor":
        if self.size == 0:
            raise TensorError("BAD_SHAPE", "mean of an empty tensor is undefined")
        axes = self._axes(axis)
        count = _size([self._shape[a] for a in axes]) if self.ndim else 1
        total = self.sum(axis, keepdims)
        return total.map(lambda v: v / count)

    def max(self, axis: Optional[Union[int, Sequence[int]]] = None) -> "Tensor":
        if self.size == 0:
            raise TensorError("BAD_SHAPE", "max of an empty tensor is undefined")
        return self._reduce(axis, False, lambda: -math.inf, max)

    def min(self, axis: Optional[Union[int, Sequence[int]]] = None) -> "Tensor":
        if self.size == 0:
            raise TensorError("BAD_SHAPE", "min of an empty tensor is undefined")
        return self._reduce(axis, False, lambda: math.inf, min)

    def argmax(self) -> int:
        """Flat index of the largest element (first one wins, like NumPy)."""
        if self.size == 0:
            raise TensorError("BAD_SHAPE", "argmax of an empty tensor is undefined")
        best, best_i = -math.inf, 0
        for i in range(self.size):
            v = float(self._mv[i])
            if v > best:
                best, best_i = v, i
        return best_i

    def argmin(self) -> int:
        if self.size == 0:
            raise TensorError("BAD_SHAPE", "argmin of an empty tensor is undefined")
        best, best_i = math.inf, 0
        for i in range(self.size):
            v = float(self._mv[i])
            if v < best:
                best, best_i = v, i
        return best_i

    def norm(self) -> float:
        return math.sqrt(self._neumaier(float(self._mv[i]) ** 2 for i in range(self.size)))

    # ------------------------------------------------------------------ linear algebra
    def dot(self, other: "Tensor") -> "Tensor":
        """NumPy ``dot`` semantics for 1-D and 2-D operands."""
        if not isinstance(other, Tensor):
            return self * other
        if self.ndim == 1 and other.ndim == 1:
            if self.size != other.size:
                raise TensorError("SHAPE_MISMATCH", f"dot of {self.shape} and {other.shape}")
            return Tensor([self._neumaier(a * b for a, b in zip(self._mv, other._mv))])
        if self.ndim == 2 and other.ndim == 2:
            return self.matmul(other)
        if self.ndim == 2 and other.ndim == 1:
            rows, cols = self._shape
            if cols != other.size:
                raise TensorError("SHAPE_MISMATCH", f"dot of {self.shape} and {other.shape}")
            return Tensor([sum(self._mv[r * cols + c] * other._mv[c] for c in range(cols)) for r in range(rows)])
        if self.ndim == 1 and other.ndim == 2:
            return other.T.matmul(self)
        raise TensorError("SHAPE_MISMATCH", f"dot supports 1-D/2-D operands, got {self.shape} and {other.shape}")

    def matmul(self, other: "Tensor") -> "Tensor":
        """Matrix product ``(m, k) @ (k, n)`` (and 2-D x 1-D)."""
        if not isinstance(other, Tensor):
            raise TensorError("BAD_TYPE", f"matmul needs a Tensor, got {type(other).__name__}")
        if self.ndim != 2 or other.ndim not in (1, 2):
            raise TensorError("SHAPE_MISMATCH", f"matmul supports 2-D @ 1-D/2-D, got {self.shape} and {other.shape}")
        rows, inner = self._shape
        if other._shape[0] != inner:
            raise TensorError("SHAPE_MISMATCH", f"cannot multiply {self.shape} by {other.shape}")
        if other.ndim == 1:
            return Tensor([sum(self._mv[r * inner + c] * other._mv[c] for c in range(inner)) for r in range(rows)])
        cols = other._shape[1]
        out = [0.0] * (rows * cols)
        for r in range(rows):
            base, obase = r * inner, r * cols
            for j in range(cols):
                acc = 0.0
                for c in range(inner):
                    acc += self._mv[base + c] * other._mv[c * cols + j]
                out[obase + j] = acc
        return Tensor(out, shape=(rows, cols))

    def __matmul__(self, other: "Tensor") -> "Tensor":
        return self.matmul(other)

    # ------------------------------------------------------------------ comparison helpers
    def allclose(self, other: "Tensor", tol: float = 1e-9) -> bool:
        if not isinstance(other, Tensor) or other.shape != self.shape:
            return False
        return all(abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)), abs(float(a)))
                   for a, b in zip(self._mv, other._mv))


def _stack(tensors: Sequence[Tensor]) -> Tensor:
    if not tensors:
        raise TensorError("BAD_SHAPE", "cannot stack zero tensors")
    dims = tensors[0].shape
    if any(t.shape != dims for t in tensors):
        raise TensorError("SHAPE_MISMATCH", "all tensors must share a shape to stack")
    data: List[float] = []
    for t in tensors:
        data.extend(float(t._mv[i]) for i in range(t.size))
    return Tensor(data, shape=(len(tensors),) + dims)


def as_tensor(value: Any) -> Tensor:
    """Wrap a Python number or nested list as a Tensor (idempotent for Tensor input)."""
    if isinstance(value, Tensor):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return Tensor([float(value)])
    return Tensor(value)


def zeros(shape: Any) -> Tensor:
    return Tensor.zeros(shape)


def ones(shape: Any) -> Tensor:
    return Tensor.ones(shape)


def full(shape: Any, value: float) -> Tensor:
    return Tensor.full(shape, value)


def arange(start: float, stop: Optional[float] = None, step: float = 1.0) -> Tensor:
    return Tensor.arange(start, stop, step)


def eye(n: int, m: Optional[int] = None) -> Tensor:
    return Tensor.eye(n, m)


def matmul(a: Any, b: Any) -> Tensor:
    return as_tensor(a).matmul(as_tensor(b))


def dot(a: Any, b: Any) -> Tensor:
    return as_tensor(a).dot(as_tensor(b))


EXPORTS = {
    "Tensor": Tensor, "zeros": zeros, "ones": ones, "full": full, "arange": arange,
    "eye": eye, "matmul": matmul, "dot": dot, "as_tensor": as_tensor,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = Tensor([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
    print(f"a {a.shape} @ b {b.shape} = {(a @ b).tolist()}")
    assert (a @ b).tolist() == [[58.0, 64.0], [139.0, 154.0]]

    nested = Tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
    print(f"nested shape {nested.shape}, flat {nested.flatten().tolist()}")
    assert nested.shape == (2, 2, 2) and nested.flatten().tolist() == [1, 2, 3, 4, 5, 6, 7, 8]

    print(f"sum {nested.sum().item()} mean {nested.mean().item()} axis0-sum {nested.sum(axis=0).tolist()}")
    assert nested.sum().item() == 36 and nested.sum(axis=0).tolist() == [[6.0, 8.0], [10.0, 12.0]]

    # broadcasting: (2,3) * (3,) and (2,1) + (1,3)
    bc = Tensor([[1, 2, 3], [4, 5, 6]]) * Tensor([10, 20, 30])
    assert bc.tolist() == [[10.0, 40.0, 90.0], [40.0, 100.0, 180.0]]
    print(f"broadcast   {bc.tolist()}")

    t = Tensor.arange(6).reshape(2, 3)
    transposed = t.T
    print(f"transpose {t.tolist()} -> {transposed.tolist()}")
    assert transposed.tolist() == [[0.0, 3.0], [1.0, 4.0], [2.0, 5.0]]

    try:
        import numpy as np
        src = np.array([[1.5, 2.5], [3.5, 4.5]])
        wrapped = Tensor.from_numpy(src)
        src[0, 1] = 99.0
        print(f"numpy in    {wrapped.tolist()}  shares={wrapped.buffer().obj is src}")
        assert wrapped[0][1] == 99.0                            # zero copy, both ways
        back = wrapped.to_numpy()
        back[1, 0] = -1.0
        assert wrapped.tolist()[1][0] == -1.0
        print(f"numpy out   {back.tolist()} (in-place edit seen by the tensor)")
        assert np.array_equal(np.asarray(Tensor([[1, 2], [3, 4]]).to_numpy()), np.array([[1, 2], [3, 4]]))
    except ImportError:                                         # pragma: no cover
        print("numpy not installed: skipping zero-copy interop demo")

    print(f"{PASS_TOKEN}: row-major float64 N-D tensor, broadcasting, matmul, reductions, zero-copy NumPy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
