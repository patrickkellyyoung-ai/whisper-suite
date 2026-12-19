"""WHISP-051: typed WIR (Whisper IR) core definitions.

The SSA-based intermediate representation every later Whisper Lang
stage speaks (lowering 052-054, verifier 055, optimizers 056-057,
VM/native codegen 058+):

* **Types** - `IntType` (width + signedness), `FloatType`, `BoolType`,
  `StringType`, `UnitType`, `PtrType`, `ArrayType`, `StructType`,
  `FuncType`, `TupleType`, with a compact text syntax
  (``i64``, ``ptr<f64>``, ``[i32; 4]``, ``fn(i64, str) -> bool``)
  parsed by `parse_type`.
* **Values** - `Constant` literals and `Operand` SSA references.
* **Instructions** - opcode + optional result operand + args, with
  terminators (``ret``, ``br``, `cond_br`, ``switch``, ``unreachable``)
  distinguished by `TERMINATOR_OPS`.
* **Basic blocks / functions / module** - labeled blocks, typed
  parameters, struct declarations and globals, deterministic
  pretty-printing, and JSON-able `to_dict`/`from_dict` round-trips.
* **FunctionBuilder** - emission helper with automatic SSA naming so
  lowering passes produce readable WIR without hand-threading counters.

Text form (indentation 2 spaces, one instruction per line)::

    module "demo"
    struct Point { x: i64, y: i64 }
    fn @add(i64 %a, i64 %b) -> i64 {
      entry:
        %t0 = add %a, %b : i64
        ret %t0 : i64
    }
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------
class WirType:
    """Base of all WIR types. Rendered with `str(type)`."""

    __slots__ = ()

    def to_dict(self) -> dict:  # pragma: no cover - overridden per subclass
        return {"kind": "unknown"}


@dataclass(frozen=True)
class IntType(WirType):
    bits: int = 64
    signed: bool = True

    def __post_init__(self):
        if self.bits not in (8, 16, 32, 64, 128):
            raise ValueError(f"int width must be 8/16/32/64/128, got {self.bits}")
    def __str__(self):
        return ("i" if self.signed else "u") + str(self.bits)
    def to_dict(self):
        return {"kind": "int", "bits": self.bits, "signed": self.signed}


@dataclass(frozen=True)
class FloatType(WirType):
    bits: int = 64

    def __post_init__(self):
        if self.bits not in (16, 32, 64):
            raise ValueError(f"float width must be 16/32/64, got {self.bits}")
    def __str__(self):
        return "f" + str(self.bits)
    def to_dict(self):
        return {"kind": "float", "bits": self.bits}


@dataclass(frozen=True)
class BoolType(WirType):
    def __str__(self): return "bool"
    def to_dict(self): return {"kind": "bool"}


@dataclass(frozen=True)
class StringType(WirType):
    def __str__(self): return "str"
    def to_dict(self): return {"kind": "str"}


@dataclass(frozen=True)
class UnitType(WirType):
    def __str__(self): return "()"
    def to_dict(self): return {"kind": "unit"}


@dataclass(frozen=True)
class PtrType(WirType):
    elem: WirType

    def __str__(self): return f"ptr<{self.elem}>"
    def to_dict(self): return {"kind": "ptr", "elem": self.elem.to_dict()}


@dataclass(frozen=True)
class ArrayType(WirType):
    elem: WirType
    length: Optional[int] = None  # None = slice-like [T]

    def __str__(self):
        return f"[{self.elem}]" if self.length is None else f"[{self.elem}; {self.length}]"
    def to_dict(self):
        return {"kind": "array", "elem": self.elem.to_dict(), "length": self.length}


@dataclass(frozen=True)
class StructType(WirType):
    name: str
    fields: tuple = ()  # tuple[tuple[str, WirType], ...]; empty = opaque decl

    def __str__(self):
        if not self.fields:
            return self.name
        inner = ", ".join(f"{n}: {t}" for n, t in self.fields)
        return f"{self.name} {{ {inner} }}" if self.name else f"{{ {inner} }}"
    def to_dict(self):
        return {"kind": "struct", "name": self.name,
                "fields": [[n, t.to_dict()] for n, t in self.fields]}


@dataclass(frozen=True)
class TupleType(WirType):
    elems: tuple = ()

    def __str__(self):
        return "(" + ", ".join(str(e) for e in self.elems) + ")"
    def to_dict(self):
        return {"kind": "tuple", "elems": [e.to_dict() for e in self.elems]}


@dataclass(frozen=True)
class FuncType(WirType):
    params: tuple = ()
    ret: WirType = field(default_factory=UnitType)

    def __str__(self):
        return f"fn({', '.join(str(p) for p in self.params)}) -> {self.ret}"
    def to_dict(self):
        return {"kind": "fn", "params": [p.to_dict() for p in self.params],
                "ret": self.ret.to_dict()}


def type_from_dict(data: dict) -> WirType:
    kind = data.get("kind")
    if kind == "int":
        return IntType(int(data["bits"]), bool(data["signed"]))
    if kind == "float":
        return FloatType(int(data["bits"]))
    if kind == "bool":
        return BoolType()
    if kind == "str":
        return StringType()
    if kind == "unit":
        return UnitType()
    if kind == "ptr":
        return PtrType(type_from_dict(data["elem"]))
    if kind == "array":
        return ArrayType(type_from_dict(data["elem"]), data.get("length"))
    if kind == "struct":
        return StructType(str(data.get("name", "")),
                          tuple((n, type_from_dict(t)) for n, t in data.get("fields", [])))
    if kind == "tuple":
        return TupleType(tuple(type_from_dict(e) for e in data.get("elems", [])))
    if kind == "fn":
        return FuncType(tuple(type_from_dict(p) for p in data.get("params", [])),
                        type_from_dict(data.get("ret", {"kind": "unit"})))
    if kind == "unknown":
        return UnitType()
    raise ValueError(f"unknown WIR type kind: {kind!r}")


_PRIMITIVES = {}
for _bits in (8, 16, 32, 64, 128):
    _PRIMITIVES[f"i{_bits}"] = IntType(_bits, True)
    _PRIMITIVES[f"u{_bits}"] = IntType(_bits, False)
for _bits in (16, 32, 64):
    _PRIMITIVES[f"f{_bits}"] = FloatType(_bits)
_PRIMITIVES.update({"bool": BoolType(), "str": StringType(), "()": UnitType()})


def parse_type(text: str) -> WirType:
    """Parse the compact WIR type syntax (``i64``, ``ptr<f64>``,
    ``[i32; 4]``, ``fn(i64, str) -> bool``, ``(i64, bool)``, names)."""
    s = str(text).strip()
    if s in _PRIMITIVES:
        return _PRIMITIVES[s]
    if s.startswith("ptr<") and s.endswith(">"):
        return PtrType(parse_type(s[4:-1]))
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if ";" in inner:
            elem_text, len_text = inner.rsplit(";", 1)
            return ArrayType(parse_type(elem_text.strip()), int(len_text.strip()))
        return ArrayType(parse_type(inner), None)
    if s.startswith("fn("):
        close = s.index(")")
        params_text = s[3:close].strip()  # after "fn(" ... s[2] == '('
        # s = "fn(...)": params between first '(' and its matching ')'.
        params_text = s[s.index("(") + 1:close].strip()
        params = tuple(parse_type(p) for p in params_text.split(",") if p.strip())
        rest = s[close + 1:].strip()
        ret = parse_type(rest[2:].strip()) if rest.startswith("->") else UnitType()
        return FuncType(params, ret)
    if s.startswith("(") and s.endswith(")"):
        inner = s[1:-1].strip()
        if not inner:
            return UnitType()
        return TupleType(tuple(parse_type(p) for p in inner.split(",")))
    if re.fullmatch(r"[A-Za-z_][\w.]*", s):
        return StructType(s, ())
    raise ValueError(f"cannot parse WIR type: {text!r}")


def const_int(value: int, bits: int = 64, signed: bool = True) -> "Constant":
    return Constant(int(value), IntType(bits, signed))


def const_float(value: float, bits: int = 64) -> "Constant":
    return Constant(float(value), FloatType(bits))


def const_bool(value: bool) -> "Constant":
    return Constant(bool(value), BoolType())


def const_str(value: str) -> "Constant":
    return Constant(str(value), StringType())


def const_unit() -> "Constant":
    return Constant(None, UnitType())


# ---------------------------------------------------------------------------
# Values & instructions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Constant:
    value: Any
    ty: WirType

    def render(self) -> str:
        if isinstance(self.ty, StringType):
            return json.dumps(str(self.value))
        if isinstance(self.ty, BoolType):
            return "true" if self.value else "false"
        if isinstance(self.ty, UnitType):
            return "()"
        if isinstance(self.ty, FloatType):
            return repr(float(self.value))
        return str(self.value)

    def to_dict(self) -> dict:
        return {"const": self.value, "type": self.ty.to_dict()}


@dataclass(frozen=True)
class Operand:
    """An SSA value reference (parameter, instruction result, global)."""
    name: str  # bare name without '%' (globals may carry '@')
    ty: WirType | None = None

    def render(self) -> str:
        return "%" + self.name if not self.name.startswith("@") else self.name

    def to_dict(self) -> dict:
        return {"operand": self.name,
                "type": self.ty.to_dict() if self.ty is not None else None}


@dataclass
class Instruction:
    op: str
    result: Operand | None = None
    args: tuple = ()
    ty: WirType | None = None
    attrs: dict = field(default_factory=dict)

    @property
    def is_terminator(self) -> bool:
        return self.op in TERMINATOR_OPS

    def render(self) -> str:
        arg_text = ", ".join(render_value(a) for a in self.args)
        lhs = f"{self.result.render()} = " if self.result is not None else ""
        type_text = f" : {self.ty}" if self.ty is not None and self.result is not None else ""
        return f"{lhs}{self.op} {arg_text}{type_text}".rstrip()

    def to_dict(self) -> dict:
        return {"op": self.op,
                "result": self.result.to_dict() if self.result else None,
                "args": [value_to_dict(a) for a in self.args],
                "type": self.ty.to_dict() if self.ty is not None else None,
                "attrs": dict(self.attrs)}


TERMINATOR_OPS = frozenset({"ret", "br", "cond_br", "switch", "unreachable"})

# Known opcodes (the verifier/codegen tickets extend semantics; the
# container itself stays permissive but records the vocabulary).
KNOWN_OPS = frozenset({
    "const", "add", "sub", "mul", "div", "rem", "neg", "not",
    "eq", "ne", "lt", "le", "gt", "ge", "and", "or", "xor", "shl", "shr",
    "call", "ret", "br", "cond_br", "switch", "unreachable", "phi",
    "load", "store", "alloc", "free", "field_get", "field_set",
    "index", "len", "str_concat", "cast", "move",
})


def render_value(v) -> str:
    if isinstance(v, (Constant, Operand)):
        return v.render()
    if isinstance(v, str):
        return v  # raw label / callee text (e.g. block labels, @fn)
    return str(v)


def value_to_dict(v) -> dict:
    if isinstance(v, Constant):
        return v.to_dict()
    if isinstance(v, Operand):
        return v.to_dict()
    return {"raw": str(v)}


def value_from_dict(data: dict):
    if "const" in data:
        return Constant(data["const"], type_from_dict(data["type"]))
    if "operand" in data:
        return Operand(data["operand"],
                       type_from_dict(data["type"]) if data.get("type") else None)
    return str(data.get("raw", ""))


@dataclass
class BasicBlock:
    label: str
    instructions: list[Instruction] = field(default_factory=list)
    terminator: Optional[Instruction] = None

    def add(self, instr: Instruction) -> Instruction:
        """Append an instruction (or set it as terminator when terminator-op)."""
        if instr.is_terminator:
            if self.terminator is not None:
                raise ValueError(f"block {self.label!r} already has a terminator")
            self.terminator = instr
        else:
            self.instructions.append(instr)
        return instr

    def successors(self) -> list[str]:
        if self.terminator is None:
            return []
        return [a for a in self.terminator.args if isinstance(a, str)]

    def render(self) -> list[str]:
        lines = [f"  {self.label}:"]
        for instr in self.instructions:
            lines.append("    " + instr.render())
        if self.terminator is not None:
            lines.append("    " + self.terminator.render())
        return lines

    def to_dict(self) -> dict:
        return {"label": self.label,
                "instructions": [i.to_dict() for i in self.instructions],
                "terminator": self.terminator.to_dict() if self.terminator else None}

    @classmethod
    def from_dict(cls, data: dict) -> "BasicBlock":
        block = cls(str(data["label"]))
        block.instructions = [instruction_from_dict(d) for d in data.get("instructions", [])]
        if data.get("terminator"):
            block.terminator = instruction_from_dict(data["terminator"])
        return block


def instruction_from_dict(data: dict) -> Instruction:
    return Instruction(
        op=str(data["op"]),
        result=Operand(data["result"]["operand"], type_from_dict(data["result"]["type"]))
        if data.get("result") else None,
        args=tuple(value_from_dict(a) for a in data.get("args", [])),
        ty=type_from_dict(data["type"]) if data.get("type") else None,
        attrs=dict(data.get("attrs", {})),
    )


@dataclass
class Function:
    name: str
    params: list[Operand] = field(default_factory=list)
    ret_type: WirType = field(default_factory=UnitType)
    blocks: list[BasicBlock] = field(default_factory=list)
    is_declaration: bool = False

    @property
    def entry(self) -> BasicBlock | None:
        return self.blocks[0] if self.blocks else None

    def add_block(self, label: str | None = None) -> BasicBlock:
        if label is None:
            label = f"b{len(self.blocks)}"
        if any(b.label == label for b in self.blocks):
            raise ValueError(f"duplicate block label {label!r} in @{self.name}")
        block = BasicBlock(label)
        self.blocks.append(block)
        return block

    def block(self, label: str) -> BasicBlock:
        for b in self.blocks:
            if b.label == label:
                return b
        raise KeyError(f"no block {label!r} in @{self.name}")

    def signature(self) -> str:
        params = ", ".join(f"{p.ty} {p.render()}" if p.ty else p.render() for p in self.params)
        return f"fn @{self.name}({params}) -> {self.ret_type}"

    def predecessors(self) -> dict[str, list[str]]:
        preds: dict[str, list[str]] = {b.label: [] for b in self.blocks}
        for b in self.blocks:
            for succ in b.successors():
                if succ in preds:
                    preds[succ].append(b.label)
        return preds

    def render(self) -> list[str]:
        lines = [self.signature() + (";" if self.is_declaration else " {")]
        if not self.is_declaration:
            for block in self.blocks:
                lines.extend(block.render())
            lines.append("}")
        return lines

    def to_dict(self) -> dict:
        return {"name": self.name,
                "params": [p.to_dict() for p in self.params],
                "ret_type": self.ret_type.to_dict(),
                "is_declaration": self.is_declaration,
                "blocks": [b.to_dict() for b in self.blocks]}

    @classmethod
    def from_dict(cls, data: dict) -> "Function":
        return cls(
            name=str(data["name"]),
            params=[Operand(p["operand"], type_from_dict(p["type"]) if p.get("type") else None)
                    for p in data.get("params", [])],
            ret_type=type_from_dict(data.get("ret_type", {"kind": "unit"})),
            blocks=[BasicBlock.from_dict(b) for b in data.get("blocks", [])],
            is_declaration=bool(data.get("is_declaration", False)),
        )


@dataclass
class GlobalVar:
    name: str
    ty: WirType
    init: Constant | None = None

    def render(self) -> str:
        init = f" = {self.init.render()}" if self.init is not None else ""
        return f"global @{self.name} : {self.ty}{init}"

    def to_dict(self) -> dict:
        return {"name": self.name, "type": self.ty.to_dict(),
                "init": self.init.to_dict() if self.init else None}


@dataclass
class Module:
    name: str = "main"
    functions: dict[str, Function] = field(default_factory=dict)
    structs: dict[str, StructType] = field(default_factory=dict)
    globals: list[GlobalVar] = field(default_factory=list)

    def add_function(self, fn: Function) -> Function:
        if fn.name in self.functions:
            raise ValueError(f"duplicate function @{fn.name}")
        self.functions[fn.name] = fn
        return fn

    def function(self, name: str) -> Function:
        try:
            return self.functions[name]
        except KeyError:
            raise KeyError(f"no function @{name} in module {self.name!r}") from None

    def add_struct(self, struct: StructType) -> StructType:
        previous = self.structs.get(struct.name)
        if previous is not None and previous != struct:
            raise ValueError(f"conflicting struct declaration for {struct.name!r}")
        self.structs[struct.name] = struct
        return struct

    def validate_structure(self) -> list[str]:
        """Cheap container-level checks (deep verification is WHISP-055)."""
        errors: list[str] = []
        for g in self.globals:
            if not g.name:
                errors.append("global with empty name")
        for fn in self.functions.values():
            labels = [b.label for b in fn.blocks]
            if len(labels) != len(set(labels)):
                errors.append(f"@{fn.name}: duplicate block labels")
            if not fn.is_declaration and not fn.blocks:
                errors.append(f"@{fn.name}: definition has no basic blocks")
            for b in fn.blocks:
                if not fn.is_declaration and b.terminator is None:
                    errors.append(f"@{fn.name} block {b.label!r}: missing terminator")
                for succ in b.successors():
                    if succ not in labels:
                        errors.append(f"@{fn.name} block {b.label!r}: unknown successor {succ!r}")
        return errors

    def pretty_print(self) -> str:
        lines = [f'module "{self.name}"']
        for st in self.structs.values():
            lines.append(str(st))
        for g in self.globals:
            lines.append(g.render())
        for fn in self.functions.values():
            lines.extend(fn.render())
        return "\n".join(lines) + "\n"

    to_text = pretty_print

    def to_dict(self) -> dict:
        return {"name": self.name,
                "structs": [s.to_dict() for s in self.structs.values()],
                "globals": [g.to_dict() for g in self.globals],
                "functions": [f.to_dict() for f in self.functions.values()]}

    @classmethod
    def from_dict(cls, data: dict) -> "Module":
        module = cls(name=str(data.get("name", "main")))
        for sdata in data.get("structs", []):
            st = type_from_dict(sdata)
            module.structs[st.name] = st
        for gdata in data.get("globals", []):
            init = value_from_dict(gdata["init"]) if gdata.get("init") else None
            module.globals.append(GlobalVar(gdata["name"], type_from_dict(gdata["type"]), init))
        for fdata in data.get("functions", []):
            fn = Function.from_dict(fdata)
            module.functions[fn.name] = fn
        return module


class FunctionBuilder:
    """Emission helper: automatic SSA naming + current-block tracking."""

    def __init__(self, function: Function):
        self.function = function
        self.current: BasicBlock | None = function.entry
        self._counter = 0

    def block(self, label: str | None = None) -> BasicBlock:
        self.current = self.function.add_block(label)
        return self.current

    def _fresh(self, name: str | None) -> str:
        if name:
            return name
        fresh = f"t{self._counter}"
        self._counter += 1
        return fresh

    def emit(self, op: str, *args, result_type: WirType | None = None,
             name: str | None = None, attrs: dict | None = None) -> Operand:
        if self.current is None:
            raise ValueError("builder has no current block; call .block() first")
        result = Operand(self._fresh(name), result_type)
        self.current.add(Instruction(op=op, result=result, args=tuple(args),
                                     ty=result_type, attrs=dict(attrs or {})))
        return result

    def terminator(self, op: str, *args) -> Instruction:
        if self.current is None:
            raise ValueError("builder has no current block; call .block() first")
        instr = Instruction(op=op, result=None, args=tuple(args), ty=None)
        self.current.add(instr)
        return instr

    def ret(self, value=None) -> Instruction:
        return self.terminator("ret", *((value,) if value is not None else ()))

    def br(self, label: str) -> Instruction:
        return self.terminator("br", label)

    def cond_br(self, cond, then_label: str, else_label: str) -> Instruction:
        return self.terminator("cond_br", cond, then_label, else_label)


__all__ = [
    "KNOWN_OPS",
    "TERMINATOR_OPS",
    "ArrayType",
    "BasicBlock",
    "BoolType",
    "Constant",
    "FloatType",
    "FuncType",
    "Function",
    "FunctionBuilder",
    "GlobalVar",
    "Instruction",
    "IntType",
    "Module",
    "Operand",
    "PtrType",
    "StringType",
    "StructType",
    "TupleType",
    "UnitType",
    "WirType",
    "const_bool",
    "const_float",
    "const_int",
    "const_str",
    "const_unit",
    "parse_type",
    "type_from_dict",
]
