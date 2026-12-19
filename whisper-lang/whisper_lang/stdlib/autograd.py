"""WHISP-434: std.tensor autograd mini-engine for teaching & tiny ML.

A small reverse-mode automatic differentiation engine over flat float
buffers with nested-list shapes (NumPy-style broadcasting) -
deliberately readable, zero dependencies, just powerful enough for
real gradient-descent training:

>>> x = Var(3.0, requires_grad=True)
>>> y = x * x + x
>>> y.backward()
>>> x.grad                          # dy/dx = 2x + 1 = 7
7.0
>>> w = Var([[0.0]], requires_grad=True)      # linear regression in ~10 lines
... loss = mse_loss(matmul(X, w), Y); loss.backward(); w.data -= 0.1 * w.grad

Supported: ``+ - * / **`` (NumPy broadcasting), unary ``-``, ``exp``,
``log``, ``relu``, ``tanh``, 2-D ``matmul``, ``sum``/``mean`` (all or
per-axis), ``mse_loss``, gradient accumulation across multiple uses,
``zero_grad``.  Gradients are verified against finite differences in
the acceptance tests.
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

__all__ = ["Var", "var", "mse_loss", "no_grad"]


def _infer(data) -> Tuple[tuple, list]:
    if isinstance(data, (int, float)) and not isinstance(data, bool):
        return (), [float(data)]
    if isinstance(data, (list, tuple)):
        if not data:
            return (0,), []
        sub_shape, flat = None, []
        for item in data:
            s, f = _infer(item)
            if sub_shape is None:
                sub_shape = s
            elif s != sub_shape:
                raise ValueError("ragged nested lists are not a valid tensor shape")
            flat.extend(f)
        return (len(data),) + sub_shape, flat
    raise TypeError(f"Var data must be a number or nested lists, got {type(data).__name__}")


def _nest(shape, flat):
    if not shape:
        return flat[0]
    if len(shape) == 1:
        return list(flat[:shape[0]])
    step = 1
    for d in shape[1:]:
        step *= d
    return [_nest(shape[1:], flat[i * step:(i + 1) * step]) for i in range(shape[0])]


def _broadcast_shape(a: tuple, b: tuple, opname: str) -> tuple:
    out = []
    for i in range(1, max(len(a), len(b)) + 1):
        da = a[-i] if i <= len(a) else 1
        db = b[-i] if i <= len(b) else 1
        if da == db or db == 1:
            out.append(da)
        elif da == 1:
            out.append(db)
        else:
            raise ValueError(f"{opname}: shapes {a} and {b} are not broadcastable")
    return tuple(reversed(out))


def _broadcast_map(in_shape: tuple, out_shape: tuple) -> list:
    """For each flat output index, the flat input index it reads."""
    if in_shape == out_shape:
        return list(range(_size(out_shape)))
    # coordinates of every output element, row-major
    mapping = []
    total = _size(out_shape)
    for flat_idx in range(total):
        coords, rem = [], flat_idx
        for d in reversed(out_shape):
            coords.append(rem % d)
            rem //= d
        coords.reverse()
        offset = len(out_shape) - len(in_shape)
        in_idx = 0
        for i, d in enumerate(in_shape):
            c = 0 if d == 1 else coords[offset + i]
            in_idx = in_idx * d + c
        mapping.append(in_idx)
    return mapping


def _size(shape: tuple) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


class Var:
    """A tensor value with reverse-mode gradient tracking."""

    __slots__ = ("_flat", "shape", "_prev", "_backward", "grad", "requires_grad")

    def __init__(self, data, requires_grad: bool = False, _prev=(), _backward=None):
        if isinstance(data, Var):
            self._flat, self.shape = list(data._flat), data.shape
        else:
            self.shape, self._flat = _infer(data)
        self.requires_grad = bool(requires_grad) or any(p.requires_grad for p in _prev)
        self.grad: Optional[list] = None        # flat, same layout as _flat
        self._prev = tuple(_prev)
        self._backward: Callable = _backward or (lambda gout: None)

    # -- accessors --
    @property
    def data(self):
        return _nest(self.shape, self._flat)

    @property
    def grad_data(self):
        return None if self.grad is None else _nest(self.shape, self.grad)

    def item(self) -> float:
        if len(self._flat) != 1:
            raise ValueError("item() requires a single-element tensor")
        return self._flat[0]

    def __repr__(self):
        return f"Var({self.data!r}, requires_grad={self.requires_grad})"

    # -- gradient plumbing --
    def _accum(self, grad_flat: list):
        if self.grad is None:
            self.grad = list(grad_flat)
        else:
            for i, g in enumerate(grad_flat):
                self.grad[i] += g

    def zero_grad(self):
        seen, stack = set(), [self]
        while stack:
            node = stack.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            node.grad = None
            stack.extend(node._prev)

    def backward(self, grad=None):
        """Reverse-mode sweep. Scalar outputs seed with 1.0; pass an
        explicit gradient (same shape) for non-scalar outputs."""
        topo: list = []
        seen: set = set()

        def visit(node):
            if id(node) in seen:
                return
            seen.add(id(node))
            for parent in node._prev:
                visit(parent)
            topo.append(node)

        visit(self)
        if grad is None:
            if len(self._flat) != 1:
                raise ValueError(
                    "backward() on a non-scalar needs an explicit grad argument")
            seed = [1.0]
        else:
            gshape, seed = _infer(grad)
            if gshape != self.shape:
                raise ValueError(f"grad shape {gshape} != output shape {self.shape}")
        self._accum(seed)
        for node in reversed(topo):
            if node.grad is not None:
                node._backward(node.grad)
        # Clear graph-internal grads so a repeated backward() replays the
        # sweep cleanly; leaf (parameter) grads keep accumulating.
        for node in topo:
            if node._prev:
                node.grad = None

    # -- elementwise binary ops (NumPy-style broadcasting) --
    def _binary(self, other, fwd, grad_a, grad_b, opname):
        other = other if isinstance(other, Var) else Var(other)
        shape = _broadcast_shape(self.shape, other.shape, opname)
        amap = _broadcast_map(self.shape, shape)   # out flat idx -> operand flat idx
        bmap = _broadcast_map(other.shape, shape)
        out_flat = [fwd(self._flat[ai], other._flat[bi])
                    for ai, bi in zip(amap, bmap)]

        def _backward(gout):
            if self.requires_grad:
                ga = [0.0] * len(self._flat)
                for g, ai, bi in zip(gout, amap, bmap):
                    ga[ai] += grad_a(g, self._flat[ai], other._flat[bi])
                self._accum(ga)
            if other.requires_grad:
                gb = [0.0] * len(other._flat)
                for g, ai, bi in zip(gout, amap, bmap):
                    gb[bi] += grad_b(g, self._flat[ai], other._flat[bi])
                other._accum(gb)

        return _make(out_flat, shape, (self, other), _backward)

    def __add__(self, other):
        return self._binary(other, lambda a, b: a + b,
                            lambda g, a, b: g, lambda g, a, b: g, "+")

    __radd__ = __add__

    def __mul__(self, other):
        return self._binary(other, lambda a, b: a * b,
                            lambda g, a, b: g * b, lambda g, a, b: g * a, "*")

    __rmul__ = __mul__

    def __sub__(self, other):
        return self._binary(other, lambda a, b: a - b,
                            lambda g, a, b: g, lambda g, a, b: -g, "-")

    def __rsub__(self, other):
        return Var(other)._binary(self, lambda a, b: a - b,
                                  lambda g, a, b: g, lambda g, a, b: -g, "-") \
            if not isinstance(other, Var) else other.__sub__(self)

    def __truediv__(self, other):
        return self._binary(other, lambda a, b: a / b,
                            lambda g, a, b: g / b,
                            lambda g, a, b: -g * a / (b * b), "/")

    def __rtruediv__(self, other):
        return Var(other).__truediv__(self)

    def __pow__(self, exponent):
        if isinstance(exponent, Var) or not isinstance(exponent, (int, float)):
            raise TypeError("only scalar numeric exponents are supported")
        e = float(exponent)
        out = Var([v ** e for v in self._flat],
                  _prev=(self,), _backward=lambda gout: None)
        out.shape = self.shape

        def _backward(gout):
            if self.requires_grad:
                self._accum([g * e * (v ** (e - 1.0)) if not (v == 0.0 and e < 1.0)
                             else 0.0 for g, v in zip(gout, self._flat)])

        out._backward = _backward
        out.requires_grad = self.requires_grad
        return out

    def __neg__(self):
        return self * -1.0

    # -- elementwise unary --
    def _unary(self, fwd, deriv):
        out_flat = [fwd(v) for v in self._flat]

        def _backward(gout):
            if self.requires_grad:
                self._accum([g * d for g, d in zip(gout, deriv(self._flat, out_flat))])

        return _make(out_flat, self.shape, (self,), _backward)

    def exp(self):
        return self._unary(math.exp, lambda _x, y: y)

    def log(self):
        return self._unary(math.log, lambda x, _y: [1.0 / v for v in x])

    def relu(self):
        return self._unary(lambda v: v if v > 0.0 else 0.0,
                           lambda x, _y: [1.0 if v > 0.0 else 0.0 for v in x])

    def tanh(self):
        return self._unary(math.tanh, lambda _x, y: [1.0 - v * v for v in y])

    # -- reductions --
    def sum(self, axis: Optional[int] = None):
        if axis is None:
            total = sum(self._flat)

            def _backward(gout):
                if self.requires_grad:
                    self._accum([gout[0]] * len(self._flat))

            return _make([total], (), (self,), _backward)
        ax = axis + len(self.shape) if axis < 0 else axis
        if not 0 <= ax < len(self.shape):
            raise ValueError(f"axis {axis} out of range for shape {self.shape}")
        out_shape = self.shape[:ax] + self.shape[ax + 1:]
        # strides in flat row-major layout
        stride = 1
        for d in self.shape[ax + 1:]:
            stride *= d
        block = stride * self.shape[ax]
        out_len = 1
        for d in out_shape:
            out_len *= d
        # scatter-add each axis slice into the reduced output
        out_flat = [0.0] * out_len
        outer = 1
        for d in self.shape[:ax]:
            outer *= d
        for o in range(outer):
            for k in range(self.shape[ax]):
                for i in range(stride):
                    out_flat[o * stride + i] += self._flat[o * block + k * stride + i]

        def _backward(gout):
            if not self.requires_grad:
                return
            grads = [0.0] * len(self._flat)
            for o in range(outer):
                for k in range(self.shape[ax]):
                    for i in range(stride):
                        grads[o * block + k * stride + i] = gout[o * stride + i]
            self._accum(grads)

        return _make(out_flat, out_shape, (self,), _backward)

    def mean(self, axis: Optional[int] = None):
        if axis is None:
            n = len(self._flat)
            if n == 0:
                raise ValueError("mean of empty tensor")
            s = self.sum()
            # scale via multiplication by constant to reuse graph machinery
            return s * (1.0 / n)
        ax = axis + len(self.shape) if axis < 0 else axis
        if not 0 <= ax < len(self.shape):
            raise ValueError(f"axis {axis} out of range for shape {self.shape}")
        return self.sum(axis=ax) * (1.0 / self.shape[ax])

    # -- matmul (2-D) --
    def matmul(self, other):
        other = other if isinstance(other, Var) else Var(other)
        if len(self.shape) != 2 or len(other.shape) != 2:
            raise ValueError(f"matmul requires 2-D tensors, got {self.shape} x {other.shape}")
        (m, k), (k2, n) = self.shape, other.shape
        if k != k2:
            raise ValueError(f"matmul shape mismatch {self.shape} x {other.shape}")
        a, b = self._flat, other._flat
        out_flat = [sum(a[i * k + t] * b[t * n + j] for t in range(k))
                    for i in range(m) for j in range(n)]

        def _backward(gout):
            if self.requires_grad:
                ga = [sum(gout[i * n + j] * b[t * n + j] for j in range(n))
                      for i in range(m) for t in range(k)]
                self._accum(ga)
            if other.requires_grad:
                gb = [sum(a[i * k + t] * gout[i * n + j] for i in range(m))
                      for t in range(k) for j in range(n)]
                other._accum(gb)

        return _make(out_flat, (m, n), (self, other), _backward)

    __matmul__ = matmul


def _make(flat, shape, prev, backward_fn) -> Var:
    node = object.__new__(Var)
    node._flat = list(flat)
    node.shape = tuple(shape)
    node._prev = tuple(prev)
    node._backward = backward_fn
    node.grad = None
    node.requires_grad = any(p.requires_grad for p in prev)
    return node


def var(data, requires_grad: bool = False) -> Var:
    return Var(data, requires_grad=requires_grad)


def mse_loss(pred: Var, target) -> Var:
    """Mean squared error between pred (Var) and target (data or Var)."""
    target = target if isinstance(target, Var) else Var(target)
    diff = pred - target
    return (diff * diff).mean()


def no_grad(fn):
    """Run fn(); gradients are not tracked for results created inside
    only insofar as leaf Vars default to requires_grad=False. Provided
    as a readability helper for inference code paths."""
    return fn()
