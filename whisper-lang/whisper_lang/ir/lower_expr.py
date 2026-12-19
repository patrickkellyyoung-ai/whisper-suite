"""HIR-to-WIR expression and call lowering for Whisper (.wh) (WHISP-052).

Lowers typed expressions to straight-line WIR (SSA values inside one basic
block): literals, unary/binary arithmetic, comparisons, calls, struct
literals and field access, list literals and indexing, casts and pipes.

Input contract. The full typed HIR (WHISP-046) was not on disk when this pass
was written, so the expression-level HIR this pass consumes is defined here as
small frozen dataclasses (``HLit HVar HUnary HBinary HCompare HLogical HCall
HStruct HField HList HIndex HCast HPipe``). Every value carries or derives a
WIR type; ``from_ast`` also maps the existing frontend AST nodes
(``Literal Name Binary Pipe ListLit``) onto it, so the pass is usable today.

Instruction conventions (what later passes can rely on)
    literal        ``%t = const <Constant> : ty``  (every literal becomes an SSA value, so
                   every other op takes only SSA operands - the shape the verifier and the
                   constant-folder expect)
    arithmetic     ``add sub mul div rem`` on matching int/float operands; ``shl shr and or xor``
                   on matching ints (``and or xor`` also on bools, *eagerly*)
    string ``+``   ``str_concat %a, %b : str``
    comparison     ``eq ne lt le gt ge %a, %b : bool`` (ordering only on numbers)
    unary          ``neg %x : ty`` (signed int / float), ``not %x : bool``
    call           ``call @callee, %a0, %a1, ... : ret`` (callee is the raw ``@name`` first arg)
    struct         ``%s = alloc : Struct`` (attrs ``{"struct": name}``) then, in declaration
                   order, ``field_set %s, "field", %v``; the value of the expression is ``%s``
    field access   ``%v = field_get %s, "field" : fty``
    list literal   ``%a = alloc : [T; n]`` then ``store %a, %i, %v`` per element (``%i`` a const)
    indexing       ``%v = index %a, %i : T``
    cast           ``cast %x : to`` (int/float to int/float)
    pipe           ``x |> f(a)`` is ``call @f, %x, %a``: the piped value is the first argument

Semantics guaranteed
    * Evaluation is strictly left to right: operands, call arguments, struct fields (in
      *source* order) and list items each lower in the order written, so side effects in
      calls keep their order. (Struct ``field_set``s are then emitted in declaration order.)
    * Types are checked while lowering; a mismatch raises ``LoweringError`` with a stable
      code rather than emitting ill-typed WIR. Literals must fit their type.
    * Short-circuit ``and`` / ``or`` need control flow and belong to WHISP-053
      (``HLogical`` raises ``L003`` here instead of lowering them eagerly and wrongly).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

try:
    import whisper_lang  # noqa: F401
except ImportError:  # run as a script: python whisper_lang/ir/lower_expr.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from whisper_lang.ir.wir import (  # noqa: E402
    ArrayType,
    BoolType,
    Constant,
    FloatType,
    Function,
    FunctionBuilder,
    FuncType,
    Instruction,
    IntType,
    Operand,
    StringType,
    StructType,
    UnitType,
    WirType,
    const_bool,
    const_float,
    const_int,
    const_str,
    const_unit,
)


class LoweringError(ValueError):
    """A typing or structural problem found while lowering; ``code`` is stable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


# ------------------------------------------------------------------------------ HIR (expression level)

@dataclass(frozen=True)
class HLit:
    value: Any
    ty: WirType


@dataclass(frozen=True)
class HVar:
    name: str
    ty: WirType


@dataclass(frozen=True)
class HUnary:
    op: str                       # neg | not
    operand: Any


@dataclass(frozen=True)
class HBinary:
    op: str                       # add sub mul div rem shl shr and or xor
    left: Any
    right: Any


@dataclass(frozen=True)
class HCompare:
    op: str                       # eq ne lt le gt ge
    left: Any
    right: Any


@dataclass(frozen=True)
class HLogical:
    op: str                       # and | or  (short-circuit: lowered by WHISP-053, rejected here)
    left: Any
    right: Any


@dataclass(frozen=True)
class HCall:
    callee: str
    args: Tuple[Any, ...]
    signature: FuncType


@dataclass(frozen=True)
class HStruct:
    struct: StructType
    fields: Tuple[Tuple[str, Any], ...]     # (name, expr) in SOURCE order


@dataclass(frozen=True)
class HField:
    base: Any
    name: str


@dataclass(frozen=True)
class HList:
    items: Tuple[Any, ...]
    elem_ty: Optional[WirType] = None       # required only for an empty list


@dataclass(frozen=True)
class HIndex:
    base: Any
    index: Any


@dataclass(frozen=True)
class HCast:
    operand: Any
    to: WirType


@dataclass(frozen=True)
class HPipe:
    left: Any
    stage: HCall                            # the call without the piped value; it becomes argument 0


ARITH_OPS = ("add", "sub", "mul", "div", "rem")
BIT_OPS = ("shl", "shr", "and", "or", "xor")
COMPARE_OPS = ("eq", "ne", "lt", "le", "gt", "ge")
_ORDERING = ("lt", "le", "gt", "ge")


def _is_int(t: WirType) -> bool:
    return isinstance(t, IntType)


def _is_num(t: WirType) -> bool:
    return isinstance(t, (IntType, FloatType))


def _int_range(t: IntType) -> Tuple[int, int]:
    return (-(1 << (t.bits - 1)), (1 << (t.bits - 1)) - 1) if t.signed else (0, (1 << t.bits) - 1)


# ------------------------------------------------------------------------------ the lowerer

class ExprLowerer:
    """Lowers HIR expressions into the builder's current block; returns the SSA ``Operand`` of the value."""

    def __init__(self, builder: FunctionBuilder, env: Optional[Mapping[str, Operand]] = None) -> None:
        self.b = builder
        self.env = dict(env or {})

    # -- entry -----------------------------------------------------------------------------------
    def lower(self, e: Any) -> Operand:
        method = getattr(self, "_" + type(e).__name__, None)
        if method is None:
            raise LoweringError("L003", f"cannot lower {type(e).__name__}")
        return method(e)

    # -- leaves ------------------------------------------------------------------------------------
    def _HLit(self, e: HLit) -> Operand:
        ty, v = e.ty, e.value
        if isinstance(ty, IntType):
            if isinstance(v, bool) or not isinstance(v, int):
                raise LoweringError("L001", f"literal {v!r} is not an integer for {ty}")
            lo, hi = _int_range(ty)
            if not lo <= v <= hi:
                raise LoweringError("L004", f"literal {v} does not fit in {ty} ({lo}..{hi})")
            c = const_int(v, ty.bits, ty.signed)
        elif isinstance(ty, FloatType):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise LoweringError("L001", f"literal {v!r} is not a number for {ty}")
            c = const_float(float(v), ty.bits)
        elif isinstance(ty, BoolType):
            if not isinstance(v, bool):
                raise LoweringError("L001", f"literal {v!r} is not a bool")
            c = const_bool(v)
        elif isinstance(ty, StringType):
            if not isinstance(v, str):
                raise LoweringError("L001", f"literal {v!r} is not a string")
            c = const_str(v)
        elif isinstance(ty, UnitType):
            if v is not None:
                raise LoweringError("L001", "the unit literal carries no value")
            c = const_unit()
        else:
            raise LoweringError("L001", f"no literal form for type {ty}")
        return self.b.emit("const", c, result_type=ty)

    def _HVar(self, e: HVar) -> Operand:
        found = self.env.get(e.name)
        if found is None:
            raise LoweringError("L002", f"unknown variable {e.name!r}")
        if found.ty != e.ty:
            raise LoweringError("L001", f"variable {e.name!r} is {found.ty}, used as {e.ty}")
        return found

    # -- operators -----------------------------------------------------------------------------------
    def _HUnary(self, e: HUnary) -> Operand:
        x = self.lower(e.operand)
        if e.op == "neg":
            if not (isinstance(x.ty, FloatType) or (_is_int(x.ty) and x.ty.signed)):
                raise LoweringError("L001", f"cannot negate {x.ty}")
        elif e.op == "not":
            if not isinstance(x.ty, BoolType):
                raise LoweringError("L001", f"'not' needs bool, got {x.ty}")
        else:
            raise LoweringError("L003", f"unknown unary operator {e.op!r}")
        return self.b.emit(e.op, x, result_type=x.ty)

    def _binary_operands(self, e: Any) -> Tuple[Operand, Operand]:
        a = self.lower(e.left)          # left before right: evaluation order is part of the contract
        c = self.lower(e.right)
        if a.ty != c.ty:
            raise LoweringError("L001", f"{e.op}: operand types differ ({a.ty} vs {c.ty})")
        return a, c

    def _HBinary(self, e: HBinary) -> Operand:
        if e.op not in ARITH_OPS + BIT_OPS:
            raise LoweringError("L003", f"unknown binary operator {e.op!r}")
        a, c = self._binary_operands(e)
        t = a.ty
        if isinstance(t, StringType):
            if e.op != "add":
                raise LoweringError("L001", f"{e.op} is not defined for str")
            return self.b.emit("str_concat", a, c, result_type=t)
        if e.op in ARITH_OPS and not _is_num(t):
            raise LoweringError("L001", f"{e.op} needs numbers, got {t}")
        if e.op in ("shl", "shr") and not _is_int(t):
            raise LoweringError("L001", f"{e.op} needs integers, got {t}")
        if e.op in ("and", "or", "xor") and not (_is_int(t) or isinstance(t, BoolType)):
            raise LoweringError("L001", f"{e.op} needs integers or bools, got {t}")
        return self.b.emit(e.op, a, c, result_type=t)

    def _HCompare(self, e: HCompare) -> Operand:
        if e.op not in COMPARE_OPS:
            raise LoweringError("L003", f"unknown comparison {e.op!r}")
        a, c = self._binary_operands(e)
        t = a.ty
        if e.op in _ORDERING and not _is_num(t):
            raise LoweringError("L001", f"{e.op} orders numbers only, got {t}")
        if not (_is_num(t) or isinstance(t, (BoolType, StringType))):
            raise LoweringError("L001", f"cannot compare {t}")
        return self.b.emit(e.op, a, c, result_type=BoolType())

    def _HLogical(self, e: HLogical) -> Operand:
        raise LoweringError("L003", f"short-circuit '{e.op}' needs control flow; it is lowered by WHISP-053, not here")

    def _HCast(self, e: HCast) -> Operand:
        x = self.lower(e.operand)
        if not (_is_num(x.ty) and _is_num(e.to)):
            raise LoweringError("L001", f"cannot cast {x.ty} to {e.to}")
        return self.b.emit("cast", x, result_type=e.to)

    # -- calls ------------------------------------------------------------------------------------------
    def _call(self, callee: str, args: Sequence[Operand], sig: FuncType) -> Operand:
        if len(args) != len(sig.params):
            raise LoweringError("L006", f"{callee} takes {len(sig.params)} argument(s), got {len(args)}")
        for i, (a, want) in enumerate(zip(args, sig.params)):
            if a.ty != want:
                raise LoweringError("L006", f"{callee} argument {i + 1} is {a.ty}, expected {want}")
        return self.b.emit("call", "@" + callee, *args, result_type=sig.ret)

    def _HCall(self, e: HCall) -> Operand:
        return self._call(e.callee, [self.lower(a) for a in e.args], e.signature)

    def _HPipe(self, e: HPipe) -> Operand:
        piped = self.lower(e.left)                              # the left value is computed first, once
        rest = [self.lower(a) for a in e.stage.args]
        return self._call(e.stage.callee, [piped] + rest, e.stage.signature)

    # -- aggregates --------------------------------------------------------------------------------------
    def _HStruct(self, e: HStruct) -> Operand:
        declared = dict(e.struct.fields)
        given = [name for name, _ in e.fields]
        if len(set(given)) != len(given):
            raise LoweringError("L005", f"struct {e.struct.name} literal repeats a field")
        if set(given) != set(declared):
            missing, extra = sorted(set(declared) - set(given)), sorted(set(given) - set(declared))
            raise LoweringError("L005", f"struct {e.struct.name} literal: missing {missing}, unknown {extra}")
        values = {}
        for name, expr in e.fields:                             # evaluate in SOURCE order
            v = self.lower(expr)
            if v.ty != declared[name]:
                raise LoweringError("L005", f"field {e.struct.name}.{name} is {declared[name]}, got {v.ty}")
            values[name] = v
        obj = self.b.emit("alloc", result_type=e.struct, attrs={"struct": e.struct.name})
        for name, _ in e.struct.fields:                         # then initialise in DECLARATION order
            self.b.current.add(Instruction(op="field_set", result=None, args=(obj, name, values[name])))
        return obj

    def _HField(self, e: HField) -> Operand:
        base = self.lower(e.base)
        if not isinstance(base.ty, StructType):
            raise LoweringError("L005", f"field access on {base.ty}, which is not a struct")
        fields = dict(base.ty.fields)
        if e.name not in fields:
            raise LoweringError("L005", f"struct {base.ty.name} has no field {e.name!r}")
        return self.b.emit("field_get", base, e.name, result_type=fields[e.name])

    def _HList(self, e: HList) -> Operand:
        items = [self.lower(i) for i in e.items]
        elem = e.elem_ty if e.elem_ty is not None else (items[0].ty if items else None)
        if elem is None:
            raise LoweringError("L007", "an empty list literal needs an explicit element type")
        for k, v in enumerate(items):
            if v.ty != elem:
                raise LoweringError("L001", f"list item {k} is {v.ty}, expected {elem}")
        arr = self.b.emit("alloc", result_type=ArrayType(elem, len(items)))
        for k, v in enumerate(items):
            idx = self.b.emit("const", const_int(k), result_type=IntType(64, True))
            self.b.current.add(Instruction(op="store", result=None, args=(arr, idx, v)))
        return arr

    def _HIndex(self, e: HIndex) -> Operand:
        base = self.lower(e.base)
        idx = self.lower(e.index)
        if not isinstance(base.ty, ArrayType):
            raise LoweringError("L001", f"cannot index {base.ty}")
        if not _is_int(idx.ty):
            raise LoweringError("L001", f"index must be an integer, got {idx.ty}")
        return self.b.emit("index", base, idx, result_type=base.ty.elem)


# ------------------------------------------------------------------------------ convenience API

def lower_function(name: str, params: Sequence[Tuple[str, WirType]], body: Any) -> Function:
    """A single-block function ``name(params) -> type(body)`` returning the lowered ``body``."""
    fn = Function(name=name, params=[Operand(n, t) for n, t in params])
    builder = FunctionBuilder(fn)
    builder.block("entry")
    try:
        value = ExprLowerer(builder, {p.name: p for p in fn.params}).lower(body)
    except RecursionError:  # a pathologically nested expression must be a diagnostic, not a crash
        raise LoweringError("L008", "expression is nested too deeply to lower") from None
    fn.ret_type = value.ty
    if isinstance(value.ty, UnitType):
        builder.ret()
    else:
        builder.ret(value)
    return fn


_AST_ARITH = {"+": "add", "-": "sub", "*": "mul", "/": "div", "%": "rem", "<<": "shl", ">>": "shr",
              "&": "and", "|": "or", "^": "xor"}
_AST_COMPARE = {"==": "eq", "!=": "ne", "<": "lt", "<=": "le", ">": "gt", ">=": "ge"}
_AST_LITERAL_TYPES = {"int": IntType(64, True), "float": FloatType(64), "bool": BoolType(), "str": StringType(),
                      "string": StringType()}


def from_ast(node: Any, types: Optional[Mapping[str, WirType]] = None,
             signatures: Optional[Mapping[str, FuncType]] = None) -> Any:
    """Map frontend AST expressions (``Literal Name Binary Pipe ListLit``) onto HIR.

    ``types`` gives the type of each variable name; ``signatures`` gives each callable's signature
    (used for the right-hand side of a pipe, which must be a bare function name).
    """
    from whisper_lang.frontend import ast_nodes as A

    types, signatures = types or {}, signatures or {}
    if isinstance(node, A.Literal):
        ty = _AST_LITERAL_TYPES.get(node.kind)
        if ty is None:
            raise LoweringError("L003", f"unsupported literal kind {node.kind!r}")
        return HLit(node.value, ty)
    if isinstance(node, A.Name):
        if node.ident not in types:
            raise LoweringError("L002", f"unknown variable {node.ident!r}")
        return HVar(node.ident, types[node.ident])
    if isinstance(node, A.Binary):
        left, right = from_ast(node.left, types, signatures), from_ast(node.right, types, signatures)
        if node.op in _AST_ARITH:
            return HBinary(_AST_ARITH[node.op], left, right)
        if node.op in _AST_COMPARE:
            return HCompare(_AST_COMPARE[node.op], left, right)
        if node.op in ("and", "or", "&&", "||"):
            return HLogical("and" if node.op in ("and", "&&") else "or", left, right)
        raise LoweringError("L003", f"unsupported operator {node.op!r}")
    if isinstance(node, A.Pipe):
        if not isinstance(node.right, A.Name) or node.right.ident not in signatures:
            raise LoweringError("L006", "the right side of a pipe must be a known function name")
        return HPipe(from_ast(node.left, types, signatures), HCall(node.right.ident, (), signatures[node.right.ident]))
    if isinstance(node, A.ListLit):
        return HList(tuple(from_ast(i, types, signatures) for i in node.items))
    raise LoweringError("L003", f"cannot map {type(node).__name__} to HIR")


def main() -> int:
    i64 = IntType(64, True)
    body = HBinary("add", HVar("a", i64), HBinary("mul", HVar("b", i64), HLit(2, i64)))
    fn = lower_function("f", [("a", i64), ("b", i64)], body)
    text = "\n".join(fn.render())
    ok = ("mul %b, %t0 : i64" in text or "mul %b," in text) and "add %a," in text and "ret %" in text
    print(text)
    print("WHISP052_LOWER_EXPR_OK" if ok else "WHISP052_LOWER_EXPR_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
