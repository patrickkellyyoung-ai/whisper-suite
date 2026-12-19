"""SIMD ``vec4f`` / ``vec8f`` math primitives and LLVM/C lowering (WHISP2-014).

Whisper Lang v2.0 Pillar 1: native AI, tensor and GPU primitives.

Two cooperating layers:

1. Runtime value types :class:`Vec4f` and :class:`Vec8f` — immutable float32
   SIMD vectors with lane-wise ``+ - * /``, unary minus/abs, ``sqrt``,
   ``rsqrt``, ``fma``, ``min``/``max``/``clamp``, ``dot``/``sum``/``norm2``,
   IEEE-style edge semantics (division by zero -> signed inf, 0/0 -> NaN,
   ``sqrt`` of a negative -> NaN, ``fmin/fmax`` ignore a single NaN) and
   little-endian ``load``/``pack`` for packed float32 buffers.

2. :class:`SimdProgram` — an SSA expression builder over symbolic vector
   inputs. Expressions are built with the same Python operators/methods
   (``a + b``, ``(a * b).sqrt()``, ``simd_fma(a, b, c)``, ``x.sum()`` ...) and
   lowered to:
     * C using GCC/Clang ``vector_size`` vector extensions plus small inline
       lane helpers for sqrt/fma/min/clamp/sum, and
     * LLVM IR using ``<4 x float>`` / ``<8 x float>`` ops and intrinsics
       (``llvm.sqrt``, ``llvm.fma``, ``llvm.fabs``, ``llvm.minnum``,
       ``llvm.vector.reduce.fadd`` ...).

   ``SimdProgram.evaluate`` interprets the same program on runtime vectors so
   the lowering semantics can be cross-checked against the primitives.
"""

from __future__ import annotations

import math
import numbers
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

PASS_TOKEN = "WHISP2_014_OK"

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_C_KEYWORDS = {
    "auto", "break", "case", "char", "const", "continue", "default", "do",
    "double", "else", "enum", "extern", "float", "for", "goto", "if",
    "inline", "int", "long", "register", "restrict", "return", "short",
    "signed", "sizeof", "static", "struct", "switch", "typedef", "union",
    "unsigned", "void", "volatile", "while",
}


class SimdTypeError(ValueError):
    """Raised for invalid SIMD types, widths, operands or lowering requests."""


def _is_number(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _check_lane(value: Any) -> float:
    if not _is_number(value):
        raise SimdTypeError(f"SIMD lane must be a real number, got {type(value).__name__}")
    return float(value)


def _safe_div(a: float, b: float) -> float:
    """IEEE float division: x/0 -> signed inf, 0/0 or nan -> nan."""
    if b == 0.0:
        if a == 0.0 or math.isnan(a):
            return math.nan
        return math.copysign(math.inf, a) * (1.0 if math.copysign(1.0, b) > 0 else -1.0)
    return a / b


def _sqrt_lane(x: float) -> float:
    if math.isnan(x) or x < 0.0:
        return math.nan
    return math.sqrt(x)


def _rsqrt_lane(x: float) -> float:
    if math.isnan(x) or x < 0.0:
        return math.nan
    if x == 0.0:
        return math.inf
    return 1.0 / math.sqrt(x)


def _fmin_lane(a: float, b: float) -> float:
    if math.isnan(a):
        return b
    if math.isnan(b):
        return a
    return a if a <= b else b


def _fmax_lane(a: float, b: float) -> float:
    if math.isnan(a):
        return b
    if math.isnan(b):
        return a
    return a if a >= b else b


def _fma_lane(a: float, b: float, c: float) -> float:
    fma = getattr(math, "fma", None)
    if fma is not None:
        return fma(a, b, c)
    return a * b + c


# ---- runtime vectors ---------------------------------------------------------

class _VecBase:
    """Immutable fixed-width float32 SIMD value with lane-wise primitives."""

    __slots__ = ("_lanes",)
    WIDTH = 0

    def __init__(self, *lanes: Any) -> None:
        if len(lanes) == 1 and isinstance(lanes[0], (list, tuple)):
            lanes = tuple(lanes[0])
        if len(lanes) != self.WIDTH:
            raise SimdTypeError(
                f"{type(self).__name__} needs exactly {self.WIDTH} lanes, got {len(lanes)}"
            )
        self._lanes = tuple(_check_lane(v) for v in lanes)

    # -- constructors ---------------------------------------------------------
    @classmethod
    def splat(cls, value: Any) -> "_VecBase":
        v = _check_lane(value)
        return cls(*(v for _ in range(cls.WIDTH)))

    @classmethod
    def zeros(cls) -> "_VecBase":
        return cls.splat(0.0)

    @classmethod
    def ones(cls) -> "_VecBase":
        return cls.splat(1.0)

    @classmethod
    def from_iterable(cls, values: Iterable[Any]) -> "_VecBase":
        vals = list(values)
        if len(vals) != cls.WIDTH:
            raise SimdTypeError(
                f"{cls.__name__} needs exactly {cls.WIDTH} lanes, got {len(vals)}"
            )
        return cls(vals)

    @classmethod
    def load(cls, data: Any, offset: int = 0) -> "_VecBase":
        """Load little-endian float32 lanes from a buffer-like object."""
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise SimdTypeError("offset must be a non-negative integer")
        mv = memoryview(data).cast("B")
        need = cls.WIDTH * 4
        if offset + need > mv.nbytes:
            raise SimdTypeError(
                f"buffer of {mv.nbytes} bytes too small for {cls.__name__} at offset {offset}"
            )
        return cls(*struct.unpack_from(f"<{cls.WIDTH}f", mv, offset))

    # -- accessors -------------------------------------------------------------
    @property
    def lanes(self) -> tuple[float, ...]:
        return self._lanes

    @property
    def width(self) -> int:
        return self.WIDTH

    def __len__(self) -> int:
        return self.WIDTH

    def __iter__(self):
        return iter(self._lanes)

    def __getitem__(self, index: int) -> float:
        return self._lanes[index]

    def pack(self) -> bytes:
        return struct.pack(f"<{self.WIDTH}f", *self._lanes)

    def __repr__(self) -> str:
        inner = ", ".join(repr(v) for v in self._lanes)
        return f"{type(self).__name__}({inner})"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _VecBase):
            return self.WIDTH == other.WIDTH and self._lanes == other._lanes
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self.WIDTH, self._lanes))

    # -- operand coercion --------------------------------------------------------
    def _coerce(self, other: Any) -> "_VecBase":
        if isinstance(other, _VecBase):
            if other.WIDTH != self.WIDTH:
                raise SimdTypeError(
                    f"cannot combine {type(self).__name__} with {type(other).__name__}"
                )
            return other
        if _is_number(other):
            return type(self).splat(other)
        raise SimdTypeError(
            f"cannot combine {type(self).__name__} with {type(other).__name__}"
        )

    def _zip(self, other: Any, fn) -> "_VecBase":
        o = self._coerce(other)
        return type(self)(*(fn(a, b) for a, b in zip(self._lanes, o._lanes)))

    # -- arithmetic --------------------------------------------------------------
    def __add__(self, other: Any) -> "_VecBase":
        return self._zip(other, lambda a, b: a + b)

    def __radd__(self, other: Any) -> "_VecBase":
        return self.__add__(other)

    def __sub__(self, other: Any) -> "_VecBase":
        return self._zip(other, lambda a, b: a - b)

    def __rsub__(self, other: Any) -> "_VecBase":
        o = self._coerce(other)
        return type(self)(*(a - b for a, b in zip(o._lanes, self._lanes)))

    def __mul__(self, other: Any) -> "_VecBase":
        return self._zip(other, lambda a, b: a * b)

    def __rmul__(self, other: Any) -> "_VecBase":
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> "_VecBase":
        return self._zip(other, _safe_div)

    def __rtruediv__(self, other: Any) -> "_VecBase":
        o = self._coerce(other)
        return type(self)(*(_safe_div(a, b) for a, b in zip(o._lanes, self._lanes)))

    def __neg__(self) -> "_VecBase":
        return type(self)(*(-a for a in self._lanes))

    def __pos__(self) -> "_VecBase":
        return self

    def __abs__(self) -> "_VecBase":
        return type(self)(*(abs(a) for a in self._lanes))

    # -- math primitives ---------------------------------------------------------
    def sqrt(self) -> "_VecBase":
        return type(self)(*(_sqrt_lane(a) for a in self._lanes))

    def rsqrt(self) -> "_VecBase":
        return type(self)(*(_rsqrt_lane(a) for a in self._lanes))

    def sum(self) -> float:
        acc = 0.0
        for v in self._lanes:
            acc += v
        return acc

    def dot(self, other: "_VecBase") -> float:
        if not isinstance(other, _VecBase) or other.WIDTH != self.WIDTH:
            raise SimdTypeError("dot requires another vector of the same width")
        acc = 0.0
        for a, b in zip(self._lanes, other._lanes):
            acc += a * b
        return acc

    def norm2(self) -> float:
        return self.dot(self)

    def clamp(self, lo: Any, hi: Any) -> "_VecBase":
        return simd_clamp(self, lo, hi)


class Vec4f(_VecBase):
    """Four-lane float32 SIMD vector (128-bit)."""

    __slots__ = ()
    WIDTH = 4


class Vec8f(_VecBase):
    """Eight-lane float32 SIMD vector (256-bit)."""

    __slots__ = ()
    WIDTH = 8


# ---- unified runtime + expression math functions -----------------------------

def _vec_or_expr(*values: Any) -> str:
    kinds = set()
    for v in values:
        if isinstance(v, Expr):
            kinds.add("expr")
        elif isinstance(v, _VecBase):
            kinds.add("vec")
        elif _is_number(v):
            kinds.add("num")
        else:
            raise SimdTypeError(f"unsupported SIMD operand type {type(v).__name__}")
    if "expr" in kinds and "vec" in kinds:
        raise SimdTypeError("cannot mix symbolic Expr and runtime SIMD vectors")
    return "expr" if "expr" in kinds else "vec"


def simd_fma(a: Any, b: Any, c: Any) -> Any:
    """Lane-wise fused multiply-add: a*b + c (vectors or Expr)."""
    kind = _vec_or_expr(a, b, c)
    if kind == "expr":
        return _expr_ternary("fma", a, b, c)
    vecs = [_as_runtime_vec(x, a) for x in (a, b, c)]
    width_cls = type(vecs[0])
    for v in vecs[1:]:
        if not isinstance(v, width_cls):
            raise SimdTypeError("all fma operands must have the same SIMD width")
    return width_cls(*(_fma_lane(x, y, z) for x, y, z in zip(
        vecs[0]._lanes, vecs[1]._lanes, vecs[2]._lanes)))


def simd_min(a: Any, b: Any) -> Any:
    """Lane-wise minimum with fmin semantics (single NaN is ignored)."""
    kind = _vec_or_expr(a, b)
    if kind == "expr":
        return _expr_binary_free("min", a, b)
    a = _as_runtime_vec(a, b)
    o = a._coerce(b)
    return type(a)(*(_fmin_lane(x, y) for x, y in zip(a._lanes, o._lanes)))


def simd_max(a: Any, b: Any) -> Any:
    """Lane-wise maximum with fmax semantics (single NaN is ignored)."""
    kind = _vec_or_expr(a, b)
    if kind == "expr":
        return _expr_binary_free("max", a, b)
    a = _as_runtime_vec(a, b)
    o = a._coerce(b)
    return type(a)(*(_fmax_lane(x, y) for x, y in zip(a._lanes, o._lanes)))


def simd_clamp(v: Any, lo: Any, hi: Any) -> Any:
    """Clamp lanes to [lo, hi]; NaN inputs pass through unchanged."""
    kind = _vec_or_expr(v, lo, hi)
    if kind == "expr":
        return _expr_ternary("clamp", v, lo, hi)
    rv = _as_runtime_vec(v, v)
    rlo = rv._coerce(lo)
    rhi = rv._coerce(hi)
    out = []
    for x, l, h in zip(rv._lanes, rlo._lanes, rhi._lanes):
        if x < l:
            out.append(l)
        elif x > h:
            out.append(h)
        else:
            out.append(x)
    return type(rv)(out)


def simd_dot(a: Any, b: Any) -> Any:
    """Horizontal dot product (vector -> scalar float, or Expr sum)."""
    kind = _vec_or_expr(a, b)
    if kind == "expr":
        if not isinstance(a, Expr) or not isinstance(b, Expr):
            raise SimdTypeError("dot requires two Expr operands in symbolic mode")
        return a.dot(b)
    if not isinstance(a, _VecBase):
        raise SimdTypeError("dot requires a SIMD vector on the left")
    return a.dot(b)


def simd_sum(v: Any) -> Any:
    """Horizontal lane sum (vector -> scalar float, or Expr sum)."""
    if isinstance(v, Expr):
        return v.sum()
    if not isinstance(v, _VecBase):
        raise SimdTypeError("sum requires a SIMD vector or Expr")
    return v.sum()


def _as_runtime_vec(value: Any, template: Any) -> _VecBase:
    if isinstance(value, _VecBase):
        return value
    if isinstance(template, _VecBase):
        return template._coerce(value)
    if _is_number(value):
        raise SimdTypeError("scalar-only operands need at least one runtime vector")
    raise SimdTypeError(f"unsupported SIMD operand type {type(value).__name__}")


def _expr_binary_free(op: str, a: Any, b: Any) -> "Expr":
    exprs = [x for x in (a, b) if isinstance(x, Expr)]
    if not exprs:
        raise SimdTypeError("no Expr operand")
    prog = exprs[0].program
    ea = prog._as_expr(a)
    eb = prog._as_expr(b)
    return prog._check_vector_operands(op, ea, eb)


def _expr_ternary(op: str, a: Any, b: Any, c: Any) -> "Expr":
    exprs = [x for x in (a, b, c) if isinstance(x, Expr)]
    if not exprs:
        raise SimdTypeError("no Expr operand")
    prog = exprs[0].program
    ea, eb, ec = (prog._as_expr(x) for x in (a, b, c))
    for e in (ea, eb, ec):
        if e.scalar:
            raise SimdTypeError(f"{op} cannot take a scalar result as operand")
    return prog._make(op, ea, eb, ec)


# ---- symbolic SSA program + lowering ----------------------------------------

@dataclass
class _Node:
    op: str
    args: tuple[int, ...] = ()
    scalar: bool = False
    name: str | None = None
    value: float | None = None


class Expr:
    """Symbolic SIMD expression owned by a :class:`SimdProgram`."""

    __slots__ = ("program", "_id")

    def __init__(self, program: "SimdProgram", node_id: int) -> None:
        self.program = program
        self._id = node_id

    @property
    def node(self) -> _Node:
        return self.program.nodes[self._id]

    @property
    def scalar(self) -> bool:
        return self.node.scalar

    @property
    def width(self) -> int:
        return self.program.width

    def _binary(self, other: Any, op: str) -> "Expr":
        p = self.program
        a = self
        b = p._as_expr(other)
        return p._check_vector_operands(op, a, b)

    def __add__(self, other: Any) -> "Expr":
        return self._binary(other, "add")

    def __radd__(self, other: Any) -> "Expr":
        return self._binary(other, "add")

    def __sub__(self, other: Any) -> "Expr":
        return self._binary(other, "sub")

    def __rsub__(self, other: Any) -> "Expr":
        p = self.program
        a = p._as_expr(other)
        return p._check_vector_operands("sub", a, self)

    def __mul__(self, other: Any) -> "Expr":
        return self._binary(other, "mul")

    def __rmul__(self, other: Any) -> "Expr":
        return self._binary(other, "mul")

    def __truediv__(self, other: Any) -> "Expr":
        return self._binary(other, "div")

    def __rtruediv__(self, other: Any) -> "Expr":
        p = self.program
        a = p._as_expr(other)
        return p._check_vector_operands("div", a, self)

    def __neg__(self) -> "Expr":
        if self.scalar:
            raise SimdTypeError("cannot negate a scalar expression")
        return self.program._make("neg", self)

    def __abs__(self) -> "Expr":
        if self.scalar:
            raise SimdTypeError("cannot take abs of a scalar expression")
        return self.program._make("abs", self)

    def sqrt(self) -> "Expr":
        if self.scalar:
            raise SimdTypeError("cannot take sqrt of a scalar expression")
        return self.program._make("sqrt", self)

    def rsqrt(self) -> "Expr":
        if self.scalar:
            raise SimdTypeError("cannot take rsqrt of a scalar expression")
        return self.program._make("rsqrt", self)

    def clamp(self, lo: Any, hi: Any) -> "Expr":
        return simd_clamp(self, lo, hi)

    def sum(self) -> "Expr":
        if self.scalar:
            raise SimdTypeError("cannot reduce a scalar expression")
        return self.program._make("sum", self, scalar=True)

    def dot(self, other: Any) -> "Expr":
        if self.scalar:
            raise SimdTypeError("cannot reduce a scalar expression")
        p = self.program
        b = p._as_expr(other)
        if b.scalar:
            raise SimdTypeError("dot operand must be a vector expression")
        if b.program is not p:
            raise SimdTypeError("dot operands must belong to the same SimdProgram")
        return p._make("dot", self, b, scalar=True)

    def __repr__(self) -> str:
        return f"Expr(program={self.program.width}-lane, id={self._id}, op={self.node.op!r})"


class SimdProgram:
    """SSA builder for SIMD expressions with C and LLVM IR lowering."""

    def __init__(self, width: int = 4) -> None:
        if isinstance(width, bool) or width not in (4, 8):
            raise SimdTypeError("SimdProgram width must be 4 or 8")
        self.width = width
        self.nodes: list[_Node] = []
        self.input_names: list[str] = []

    @property
    def vec_type(self) -> str:
        return "Vec4f" if self.width == 4 else "Vec8f"

    # -- construction ---------------------------------------------------------
    def input(self, name: str) -> Expr:
        if not isinstance(name, str) or not _IDENT_RE.match(name) or name in _C_KEYWORDS:
            raise SimdTypeError(f"invalid input name {name!r}")
        if name in self.input_names:
            raise SimdTypeError(f"duplicate input name {name!r}")
        self.input_names.append(name)
        self.nodes.append(_Node(op="input", name=name))
        return Expr(self, len(self.nodes) - 1)

    def const(self, value: Any) -> Expr:
        v = _check_lane(value)
        if not math.isfinite(v):
            raise SimdTypeError("symbolic constants must be finite")
        self.nodes.append(_Node(op="const", value=v))
        return Expr(self, len(self.nodes) - 1)

    def _as_expr(self, value: Any) -> Expr:
        if isinstance(value, Expr):
            if value.program is not self:
                raise SimdTypeError("expression belongs to a different SimdProgram")
            return value
        if _is_number(value):
            return self.const(value)
        raise SimdTypeError(f"unsupported SIMD operand type {type(value).__name__}")

    def _check_vector_operands(self, op: str, a: Expr, b: Expr) -> Expr:
        if a.scalar or b.scalar:
            raise SimdTypeError(f"{op} requires vector operands, not scalar results")
        return self._make(op, a, b)

    def _make(self, op: str, *args: Expr, scalar: bool = False) -> Expr:
        ids = tuple(e._id for e in args)
        self.nodes.append(_Node(op=op, args=ids, scalar=scalar))
        return Expr(self, len(self.nodes) - 1)

    # -- validation -------------------------------------------------------------
    def _check_result(self, result: Expr) -> Expr:
        if not isinstance(result, Expr) or result.program is not self:
            raise SimdTypeError("result must be an Expr from this SimdProgram")
        return result

    # -- interpreter ------------------------------------------------------------
    def evaluate(self, inputs: Mapping[str, _VecBase], result: Expr) -> Any:
        """Interpret the built expression on runtime SIMD vectors."""
        self._check_result(result)
        cls = Vec4f if self.width == 4 else Vec8f
        values: dict[int, Any] = {}
        for idx, node in enumerate(self.nodes):
            op = node.op
            if op == "input":
                if node.name not in inputs:
                    raise SimdTypeError(f"missing input {node.name!r}")
                val = inputs[node.name]
                if not isinstance(val, _VecBase) or val.WIDTH != self.width:
                    raise SimdTypeError(
                        f"input {node.name!r} must be a {cls.__name__}")
                values[idx] = val
            elif op == "const":
                values[idx] = cls.splat(node.value)
            else:
                args = [values[i] for i in node.args]
                if op == "add":
                    values[idx] = args[0] + args[1]
                elif op == "sub":
                    values[idx] = args[0] - args[1]
                elif op == "mul":
                    values[idx] = args[0] * args[1]
                elif op == "div":
                    values[idx] = args[0] / args[1]
                elif op == "neg":
                    values[idx] = -args[0]
                elif op == "abs":
                    values[idx] = abs(args[0])
                elif op == "sqrt":
                    values[idx] = args[0].sqrt()
                elif op == "rsqrt":
                    values[idx] = args[0].rsqrt()
                elif op == "fma":
                    values[idx] = simd_fma(args[0], args[1], args[2])
                elif op == "min":
                    values[idx] = simd_min(args[0], args[1])
                elif op == "max":
                    values[idx] = simd_max(args[0], args[1])
                elif op == "clamp":
                    values[idx] = simd_clamp(args[0], args[1], args[2])
                elif op == "sum":
                    values[idx] = args[0].sum()
                elif op == "dot":
                    values[idx] = args[0].dot(args[1])
                else:  # pragma: no cover - internal invariant
                    raise SimdTypeError(f"unknown SIMD op {op!r}")
        return values[result._id]

    def _reachable(self, result: Expr) -> set[int]:
        """Node ids needed to compute ``result`` (drop dead SSA ops)."""
        needed: set[int] = set()
        stack = [result._id]
        while stack:
            idx = stack.pop()
            if idx in needed:
                continue
            needed.add(idx)
            stack.extend(self.nodes[idx].args)
        return needed

    # -- C lowering -------------------------------------------------------------
    def to_c(self, result: Expr, func_name: str = "kernel") -> str:
        """Lower the expression to portable GCC/Clang vector-extension C."""
        self._check_result(result)
        if not _IDENT_RE.match(func_name) or func_name in _C_KEYWORDS:
            raise SimdTypeError(f"invalid function name {func_name!r}")
        needed = self._reachable(result)
        width = self.width
        ctype = f"v{width}f"
        used: set[str] = set()
        operand: dict[int, str] = {}
        body: list[str] = []
        temp_id = 0

        def new_temp() -> str:
            nonlocal temp_id
            name = f"_t{temp_id}"
            temp_id += 1
            return name

        for idx, node in enumerate(self.nodes):
            if idx not in needed:
                continue
            op = node.op
            if op == "input":
                operand[idx] = node.name
                continue
            if op == "const":
                t = new_temp()
                body.append(f"    {ctype} {t} = {ctype}_splat({_c_float(node.value)});")
                operand[idx] = t
                used.add("splat")
                continue
            a = [operand[i] for i in node.args]
            if op in ("add", "sub", "mul", "div"):
                sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[op]
                t = new_temp()
                body.append(f"    {ctype} {t} = {a[0]} {sym} {a[1]};")
                operand[idx] = t
            elif op == "neg":
                t = new_temp()
                body.append(f"    {ctype} {t} = -{a[0]};")
                operand[idx] = t
            elif op in ("sqrt", "rsqrt", "abs"):
                t = new_temp()
                body.append(f"    {ctype} {t} = {ctype}_{op}({a[0]});")
                operand[idx] = t
                used.add(op)
            elif op == "fma":
                t = new_temp()
                body.append(f"    {ctype} {t} = {ctype}_fma({a[0]}, {a[1]}, {a[2]});")
                operand[idx] = t
                used.add("fma")
            elif op in ("min", "max"):
                t = new_temp()
                body.append(f"    {ctype} {t} = {ctype}_{op}({a[0]}, {a[1]});")
                operand[idx] = t
                used.add(op)
            elif op == "clamp":
                t = new_temp()
                body.append(f"    {ctype} {t} = {ctype}_clamp({a[0]}, {a[1]}, {a[2]});")
                operand[idx] = t
                used.add("clamp")
            elif op == "sum":
                t = new_temp()
                body.append(f"    float {t} = {ctype}_sum({a[0]});")
                operand[idx] = t
                used.add("sum")
            elif op == "dot":
                m = new_temp()
                body.append(f"    {ctype} {m} = {a[0]} * {a[1]};")
                t = new_temp()
                body.append(f"    float {t} = {ctype}_sum({m});")
                operand[idx] = t
                used.add("sum")
            else:  # pragma: no cover
                raise SimdTypeError(f"unknown SIMD op {op!r}")

        lines: list[str] = [
            "/* generated by whisper_lang.v2_ai.simd_types */",
            "#include <string.h>",
            "",
            f"typedef float {ctype} __attribute__((vector_size({width * 4})));",
            "",
        ]
        lines.extend(_c_helpers(ctype, width, used))
        param_list = [f"const float* in_{name}" for name in self.input_names]
        param_list.append("float* out")
        lines.append(f"void {func_name}({', '.join(param_list)}) {{")
        for name in self.input_names:
            lines.append(f"    {ctype} {name};")
            lines.append(f"    memcpy(&{name}, in_{name}, sizeof({name}));")
        lines.extend(body)
        res = operand[result._id]
        if result.scalar:
            lines.append(f"    out[0] = {res};")
        else:
            lines.append(f"    memcpy(out, &{res}, sizeof({res}));")
        lines.append("}")
        lines.append("")
        return "\n".join(lines)

    # -- LLVM IR lowering --------------------------------------------------------
    def to_llvm(self, result: Expr, func_name: str = "kernel") -> str:
        """Lower the expression to textual LLVM IR (vector types + intrinsics)."""
        self._check_result(result)
        if not _IDENT_RE.match(func_name) or func_name in _C_KEYWORDS:
            raise SimdTypeError(f"invalid function name {func_name!r}")
        needed = self._reachable(result)
        width = self.width
        vec = f"<{width} x float>"
        mask = f"<{width} x i1>"
        suffix = f"v{width}f32"
        operand: dict[int, str] = {}
        instrs: list[str] = []
        decls: set[str] = set()
        counter = 0

        def new_temp() -> str:
            nonlocal counter
            name = f"%t{counter}"
            counter += 1
            return name

        for idx, node in enumerate(self.nodes):
            if idx not in needed:
                continue
            op = node.op
            if op == "input":
                operand[idx] = f"%{node.name}"
                continue
            if op == "const":
                operand[idx] = _llvm_splat(node.value, width)
                continue
            a = [operand[i] for i in node.args]
            if op in ("add", "sub", "mul", "div"):
                ir = {"add": "fadd", "sub": "fsub", "mul": "fmul", "div": "fdiv"}[op]
                t = new_temp()
                instrs.append(f"  {t} = {ir} {vec} {a[0]}, {a[1]}")
                operand[idx] = t
            elif op == "neg":
                t = new_temp()
                instrs.append(f"  {t} = fneg {vec} {a[0]}")
                operand[idx] = t
            elif op == "sqrt":
                t = new_temp()
                instrs.append(f"  {t} = call {vec} @llvm.sqrt.{suffix}({vec} {a[0]})")
                operand[idx] = t
                decls.add(f"declare {vec} @llvm.sqrt.{suffix}({vec})")
            elif op == "rsqrt":
                s = new_temp()
                instrs.append(f"  {s} = call {vec} @llvm.sqrt.{suffix}({vec} {a[0]})")
                t = new_temp()
                instrs.append(f"  {t} = fdiv {vec} {_llvm_splat(1.0, width)}, {s}")
                operand[idx] = t
                decls.add(f"declare {vec} @llvm.sqrt.{suffix}({vec})")
            elif op == "abs":
                t = new_temp()
                instrs.append(f"  {t} = call {vec} @llvm.fabs.{suffix}({vec} {a[0]})")
                operand[idx] = t
                decls.add(f"declare {vec} @llvm.fabs.{suffix}({vec})")
            elif op == "fma":
                t = new_temp()
                instrs.append(
                    f"  {t} = call {vec} @llvm.fma.{suffix}("
                    f"{vec} {a[0]}, {vec} {a[1]}, {vec} {a[2]})")
                operand[idx] = t
                decls.add(
                    f"declare {vec} @llvm.fma.{suffix}({vec}, {vec}, {vec})")
            elif op in ("min", "max"):
                intr = "minnum" if op == "min" else "maxnum"
                t = new_temp()
                instrs.append(
                    f"  {t} = call {vec} @llvm.{intr}.{suffix}("
                    f"{vec} {a[0]}, {vec} {a[1]})")
                operand[idx] = t
                decls.add(
                    f"declare {vec} @llvm.{intr}.{suffix}({vec}, {vec})")
            elif op == "clamp":
                c1 = new_temp()
                m1 = new_temp()
                c2 = new_temp()
                t = new_temp()
                instrs.append(f"  {c1} = fcmp olt {vec} {a[0]}, {a[1]}")
                instrs.append(f"  {m1} = select {mask} {c1}, {vec} {a[1]}, {vec} {a[0]}")
                instrs.append(f"  {c2} = fcmp ogt {vec} {m1}, {a[2]}")
                instrs.append(f"  {t} = select {mask} {c2}, {vec} {a[2]}, {vec} {m1}")
                operand[idx] = t
            elif op == "sum":
                t = new_temp()
                instrs.append(
                    f"  {t} = call float @llvm.vector.reduce.fadd.{suffix}("
                    f"float -0.0, {vec} {a[0]})")
                operand[idx] = t
                decls.add(
                    f"declare float @llvm.vector.reduce.fadd.{suffix}(float, {vec})")
            elif op == "dot":
                m = new_temp()
                t = new_temp()
                instrs.append(f"  {m} = fmul {vec} {a[0]}, {a[1]}")
                instrs.append(
                    f"  {t} = call float @llvm.vector.reduce.fadd.{suffix}("
                    f"float -0.0, {vec} {m})")
                operand[idx] = t
                decls.add(
                    f"declare float @llvm.vector.reduce.fadd.{suffix}(float, {vec})")
            else:  # pragma: no cover
                raise SimdTypeError(f"unknown SIMD op {op!r}")

        params = ", ".join(f"{vec} %{name}" for name in self.input_names)
        res_type = "float" if result.scalar else vec
        res = operand[result._id]
        lines = [
            "; generated by whisper_lang.v2_ai.simd_types",
            f"define {res_type} @{func_name}({params}) {{",
            "entry:",
        ]
        lines.extend(instrs if instrs else ["  ; no operations"])
        lines.append(f"  ret {res_type} {res}")
        lines.append("}")
        if decls:
            lines.append("")
            lines.extend(sorted(decls))
        lines.append("")
        return "\n".join(lines)


def _c_float(value: float) -> str:
    """Format a finite Python float as a valid C float literal."""
    s = f"{float(value):.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _llvm_splat(value: float, width: int) -> str:
    v = f"{float(value):.9e}"
    return "<" + ", ".join(f"float {v}" for _ in range(width)) + ">"


def _c_helpers(ctype: str, width: int, used: set[str]) -> list[str]:
    helpers: dict[str, list[str]] = {
        "splat": [
            f"static inline {ctype} {ctype}_splat(float s) {{",
            f"    {ctype} r; for (int i = 0; i < {width}; ++i) r[i] = s; return r;",
            "}",
            "",
        ],
        "sqrt": [
            f"static inline {ctype} {ctype}_sqrt({ctype} x) {{",
            f"    {ctype} r; for (int i = 0; i < {width}; ++i) r[i] = __builtin_sqrtf(x[i]); return r;",
            "}",
            "",
        ],
        "rsqrt": [
            f"static inline {ctype} {ctype}_rsqrt({ctype} x) {{",
            f"    {ctype} r; for (int i = 0; i < {width}; ++i) r[i] = 1.0f / __builtin_sqrtf(x[i]); return r;",
            "}",
            "",
        ],
        "abs": [
            f"static inline {ctype} {ctype}_abs({ctype} x) {{",
            f"    {ctype} r; for (int i = 0; i < {width}; ++i) r[i] = __builtin_fabsf(x[i]); return r;",
            "}",
            "",
        ],
        "fma": [
            f"static inline {ctype} {ctype}_fma({ctype} a, {ctype} b, {ctype} c) {{",
            f"    {ctype} r; for (int i = 0; i < {width}; ++i) r[i] = __builtin_fmaf(a[i], b[i], c[i]); return r;",
            "}",
            "",
        ],
        "min": [
            f"static inline {ctype} {ctype}_min({ctype} a, {ctype} b) {{",
            f"    {ctype} r; for (int i = 0; i < {width}; ++i) r[i] = __builtin_fminf(a[i], b[i]); return r;",
            "}",
            "",
        ],
        "max": [
            f"static inline {ctype} {ctype}_max({ctype} a, {ctype} b) {{",
            f"    {ctype} r; for (int i = 0; i < {width}; ++i) r[i] = __builtin_fmaxf(a[i], b[i]); return r;",
            "}",
            "",
        ],
        "clamp": [
            f"static inline {ctype} {ctype}_clamp({ctype} x, {ctype} lo, {ctype} hi) {{",
            f"    {ctype} r; for (int i = 0; i < {width}; ++i)",
            "        r[i] = x[i] < lo[i] ? lo[i] : (x[i] > hi[i] ? hi[i] : x[i]);",
            "    return r;",
            "}",
            "",
        ],
        "sum": [
            f"static inline float {ctype}_sum({ctype} x) {{",
            f"    float acc = -0.0f; for (int i = 0; i < {width}; ++i) acc += x[i]; return acc;",
            "}",
            "",
        ],
    }
    out: list[str] = []
    for key in ("splat", "sqrt", "rsqrt", "abs", "fma", "min", "max", "clamp", "sum"):
        if key in used:
            out.extend(helpers[key])
    return out


# ---- convenience lowering helpers -------------------------------------------

def lower_to_c(expr: Expr, func_name: str = "kernel") -> str:
    """Lower an expression to C (uses the program that owns ``expr``)."""
    if not isinstance(expr, Expr):
        raise SimdTypeError("lower_to_c expects a symbolic Expr")
    return expr.program.to_c(expr, func_name=func_name)


def lower_to_llvm(expr: Expr, func_name: str = "kernel") -> str:
    """Lower an expression to LLVM IR text."""
    if not isinstance(expr, Expr):
        raise SimdTypeError("lower_to_llvm expects a symbolic Expr")
    return expr.program.to_llvm(expr, func_name=func_name)


if __name__ == "__main__":
    import unittest

    _tests = Path(__file__).resolve().parents[2] / "tests"
    _suite = unittest.defaultTestLoader.discover(
        str(_tests), pattern="test_whisp2_014_simd_types.py")
    if _suite.countTestCases() == 0 or not unittest.TextTestRunner(
            verbosity=2).run(_suite).wasSuccessful():
        raise SystemExit(1)
    print(PASS_TOKEN + ": SIMD vec4f/vec8f primitives and LLVM/C lowering verified")
