"""WHISP-433: std.tensor v2 - slice, broadcast_to, batched matmul, softmax.

Additive layer over the v1 :class:`~whisper_lang.stdlib.tensor.Tensor`
(the v1 type already provides ``reshape``, broadcasting elementwise
ops, ``transpose`` and 2-D ``matmul``).  v2 adds the missing explicit
operations as functions returning v1 ``Tensor`` objects:

>>> slice(t, (slice(None), slice(1, 3)))     # rows x cols 1:3
>>> broadcast_to(row, (4, 3))                 # materialize a broadcast
>>> matmul_batched(a3d, b3d)                  # leading batch dims broadcast
>>> softmax(logits, axis=-1)                  # numerically stable

All operations are pure-Python (no numpy required at runtime) and
raise ``TensorError`` on shape misuse.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Tuple

from whisper_lang.stdlib.tensor import Tensor, TensorError

_PySlice = slice  # builtin, captured before slice() below shadows it

__all__ = [
    "reshape", "slice", "broadcast_to", "matmul_batched", "softmax",
    "log_softmax", "broadcast_shape",
]


# --------------------------------------------------------------------------
# nested-list helpers (shape comes from the v1 Tensor)
# --------------------------------------------------------------------------
def _build(shape, fn):
    """Build nested lists for `shape`, calling fn(index_tuple) at leaves."""
    def rec(axis, prefix):
        if axis == len(shape):
            return fn(tuple(prefix))
        return [rec(axis + 1, prefix + [i]) for i in range(shape[axis])]
    if not shape:
        return fn(())
    return rec(0, [])


def _get(nested, index):
    cur = nested
    for i in index:
        cur = cur[i]
    return cur


def _flat(nested) -> list:
    if isinstance(nested, list):
        out: list = []
        for x in nested:
            out.extend(_flat(x))
        return out
    return [nested]


def broadcast_shape(a: Tuple[int, ...], b: Tuple[int, ...]) -> Tuple[int, ...]:
    """NumPy broadcast result shape for two shapes (TensorError if impossible)."""
    out = []
    for i in range(1, max(len(a), len(b)) + 1):
        da = a[-i] if i <= len(a) else 1
        db = b[-i] if i <= len(b) else 1
        if da == db or db == 1:
            out.append(da)
        elif da == 1:
            out.append(db)
        else:
            raise TensorError("EBROADCAST", f"shapes {a} and {b} are not broadcastable")
    return tuple(reversed(out))


def _aligned_index(index, in_shape, out_shape):
    """Map an output index back to an input index under broadcasting."""
    offset = len(out_shape) - len(in_shape)
    return tuple(0 if d == 1 else index[offset + i]
                 for i, d in enumerate(in_shape))


# --------------------------------------------------------------------------
# v2 operations
# --------------------------------------------------------------------------
def reshape(t: Tensor, shape) -> Tensor:
    """Reshape with optional single ``-1`` inference (row-major order)."""
    if isinstance(shape, int):
        shape = (shape,)
    shape = tuple(shape)
    flat = _flat(t.tolist())
    negs = [i for i, d in enumerate(shape) if d == -1]
    if len(negs) > 1:
        raise TensorError("ESHAPE", "at most one -1 allowed in reshape")
    if any(d < -1 for d in shape):
        raise TensorError("ESHAPE", f"invalid reshape dimensions {shape}")
    if negs:
        known = 1
        for d in shape:
            if d != -1:
                known *= d
        if known == 0 or len(flat) % known:
            raise TensorError("ESHAPE", f"cannot infer -1 for reshape {shape} from {len(flat)} elements")
        shape = tuple(len(flat) // known if d == -1 else d for d in shape)
    size = 1
    for d in shape:
        size *= d
    if size != len(flat):
        raise TensorError("ESHAPE", f"reshape {shape} has {size} elements, tensor has {len(flat)}")
    it = iter(flat)
    return Tensor(_build(shape, lambda _idx: next(it)))


def slice(t: Tensor, key) -> Tensor:
    """Basic slicing with a tuple of ``slice`` objects (one per axis up
    to ``ndim``; missing trailing axes are kept whole). Returns a new
    tensor; negative bounds/steps follow normal Python semantics."""
    if not isinstance(key, tuple):
        key = (key,)
    if len(key) > t.ndim:
        raise TensorError("ESHAPE", f"slice has {len(key)} axes but tensor is {t.ndim}-D")
    ranges = []
    for axis in range(t.ndim):
        part = key[axis] if axis < len(key) else _PySlice(None)
        if not isinstance(part, _PySlice):
            raise TensorError(
                "v2 slice() takes slice objects per axis; use tensor[...] "
                "for integer indexing", "ETYPE")
        ranges.append(range(*part.indices(t.shape[axis])))
    new_shape = tuple(len(r) for r in ranges)
    data = t.tolist()
    return Tensor(_build(new_shape,
                         lambda idx: _get(data, tuple(ranges[a][idx[a]]
                                                      for a in range(t.ndim)))))


def broadcast_to(t: Tensor, shape) -> Tensor:
    """Materialize ``t`` broadcast to ``shape`` (must be broadcast-compatible
    and grow-compatible: no dimension may shrink)."""
    shape = tuple(shape)
    if len(shape) < t.ndim:
        raise TensorError("EBROADCAST", f"cannot broadcast shape {t.shape} to smaller-rank {shape}")
    target = broadcast_shape(t.shape, shape)
    if target != shape:
        raise TensorError("EBROADCAST", f"cannot broadcast shape {t.shape} to {shape}")
    data = t.tolist()
    return Tensor(_build(shape, lambda idx: _get(data, _aligned_index(idx, t.shape, shape))))


def _matmul2d(a, b):
    rows, inner = len(a), len(b)
    cols = len(b[0]) if b else 0
    return [[sum(a[i][k] * b[k][j] for k in range(inner)) for j in range(cols)]
            for i in range(rows)]


def matmul_batched(a: Tensor, b: Tensor) -> Tensor:
    """Matrix multiplication with broadcasting over leading batch dims.
    Both operands must be at least 2-D; the last two dims are the matrix."""
    if a.ndim < 2 or b.ndim < 2:
        raise TensorError("ESHAPE", "matmul_batched requires tensors of rank >= 2")
    if a.shape[-1] != b.shape[-2]:
        raise TensorError("ESHAPE", f"matmul inner dims mismatch: {a.shape} x {b.shape}")
    batch = broadcast_shape(a.shape[:-2], b.shape[:-2])
    ad, bd = a.tolist(), b.tolist()

    def build(axis, prefix):
        if axis == len(batch):
            ai = _aligned_index(prefix, a.shape[:-2], batch)
            bi = _aligned_index(prefix, b.shape[:-2], batch)
            return _matmul2d(_get(ad, ai), _get(bd, bi))
        return [build(axis + 1, prefix + [i]) for i in range(batch[axis])]

    if not batch:
        return Tensor(_matmul2d(ad, bd))
    return Tensor(build(0, []))


def _softmax_groups(t: Tensor, axis: int, log: bool) -> Tensor:
    data = t.tolist()
    shape = t.shape
    result_shape = shape
    values: dict = {}
    # group plate indices by all coords except `axis`
    groups: dict = {}
    def visit(idx):
        key = tuple(c for i, c in enumerate(idx) if i != axis)
        groups.setdefault(key, []).append(idx)
    # enumerate every index
    def rec(ax, prefix):
        if ax == len(shape):
            visit(tuple(prefix))
            return
        for i in range(shape[ax]):
            rec(ax + 1, prefix + [i])
    rec(0, [])
    for key, idxs in groups.items():
        vals = [_get(data, i) for i in idxs]
        peak = max(vals)
        exps = [math.exp(v - peak) for v in vals]
        total = sum(exps)
        for idx, v, e in zip(idxs, vals, exps):
            values[idx] = (v - peak - math.log(total)) if log else e / total
    return Tensor(_build(result_shape, lambda idx: values[idx]))


def softmax(t: Tensor, axis: int = -1) -> Tensor:
    """Numerically stable softmax along `axis` (rows sum to 1)."""
    ax = axis + t.ndim if axis < 0 else axis
    if not 0 <= ax < t.ndim:
        raise TensorError("EAXIS", f"axis {axis} out of range for {t.ndim}-D tensor")
    return _softmax_groups(t, ax, log=False)


def log_softmax(t: Tensor, axis: int = -1) -> Tensor:
    """Numerically stable log-softmax along `axis` (exp sums to 1)."""
    ax = axis + t.ndim if axis < 0 else axis
    if not 0 <= ax < t.ndim:
        raise TensorError("EAXIS", f"axis {axis} out of range for {t.ndim}-D tensor")
    return _softmax_groups(t, ax, log=True)
