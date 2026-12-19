"""Typed WIR to compilable Rust source emitter (WHISP-063)."""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

# `codegen` is not shadowed by a standard-library module, but put the project
# root first for direct runner_cli smoke execution from this nested directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from whisper_lang.ir import wir  # noqa: E402


class NativeCodegenError(ValueError):
    """Raised when a WIR construct cannot be represented by this native subset."""


_IDENT_RE = re.compile(r"[^A-Za-z0-9_]")


def _ident(name: str) -> str:
    cleaned = _IDENT_RE.sub("_", str(name).lstrip("%@"))
    if not cleaned or cleaned[0].isdigit():
        cleaned = "_" + cleaned
    if cleaned in {"fn", "let", "struct", "enum", "match", "loop", "move", "ref",
                   "type", "where", "self", "Self", "return", "mod", "use", "pub",
                   "static", "const", "mut", "async", "await", "dyn", "trait", "impl"}:
        cleaned += "_"
    return cleaned


def _rust_string(value: Any) -> str:
    out = ['"']
    for char in str(value):
        code = ord(char)
        if char == '"':
            out.append('\\"')
        elif char == "\\":
            out.append("\\\\")
        elif char == "\n":
            out.append("\\n")
        elif char == "\r":
            out.append("\\r")
        elif char == "\t":
            out.append("\\t")
        elif code < 0x20 or code == 0x7F:
            out.append(f"\\u{{{code:x}}}")
        else:
            out.append(char)
    out.append('"')
    return "".join(out)


class NativeRustGenerator:
    """Generate a Rust library from the supported typed WIR subset.

    The emitter deliberately rejects control-flow and memory opcodes it does
    not implement. This keeps generated code honest and compilable instead of
    emitting placeholders for unsupported instructions.
    """

    def __init__(self, *, public: bool = True):
        self.public = public

    def rust_type(self, value: wir.WirType | None) -> str:
        if value is None:
            raise NativeCodegenError("WIR type annotation is required for native codegen")
        if isinstance(value, wir.IntType):
            return ("i" if value.signed else "u") + str(value.bits)
        if isinstance(value, wir.FloatType):
            if value.bits not in (32, 64):
                raise NativeCodegenError(f"Rust backend does not support float width f{value.bits}")
            return f"f{value.bits}"
        if isinstance(value, wir.BoolType):
            return "bool"
        if isinstance(value, wir.StringType):
            return "String"
        if isinstance(value, wir.UnitType):
            return "()"
        if isinstance(value, wir.StructType):
            return _ident(value.name)
        if isinstance(value, wir.PtrType):
            return f"*mut {self.rust_type(value.elem)}"
        if isinstance(value, wir.ArrayType):
            if value.length is None:
                return f"Vec<{self.rust_type(value.elem)}>"
            return f"[{self.rust_type(value.elem)}; {value.length}]"
        if isinstance(value, wir.TupleType):
            return "(" + ", ".join(self.rust_type(item) for item in value.elems) + ")"
        raise NativeCodegenError(f"unsupported WIR type {type(value).__name__}")

    def value(self, value: Any) -> str:
        if isinstance(value, wir.Operand):
            return _ident(value.name)
        if isinstance(value, wir.Constant):
            if isinstance(value.ty, wir.StringType):
                return f"{_rust_string(value.value)}.to_string()"
            if isinstance(value.ty, wir.BoolType):
                return "true" if value.value else "false"
            if isinstance(value.ty, wir.UnitType):
                return "()"
            if isinstance(value.ty, wir.FloatType):
                return repr(float(value.value))
            if isinstance(value.ty, wir.IntType):
                return f"({int(value.value)} as {self.rust_type(value.ty)})"
            raise NativeCodegenError(f"unsupported constant type {value.ty}")
        if isinstance(value, str):
            return _ident(value)
        raise NativeCodegenError(f"unsupported WIR operand {value!r}")

    def _instruction(self, instruction: wir.Instruction) -> str:
        op = instruction.op.casefold()
        args = instruction.args
        if op in {"add", "sub", "mul", "div", "rem", "eq", "ne", "lt", "le", "gt", "ge",
                  "and", "or", "xor", "shl", "shr"}:
            if len(args) != 2:
                raise NativeCodegenError(f"{op} expects two operands")
            operators = {"add": "+", "sub": "-", "mul": "*", "div": "/", "rem": "%",
                         "eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">",
                         "ge": ">=", "xor": "^", "shl": "<<", "shr": ">>"}
            if op in {"and", "or"}:
                operator = ("&&" if op == "and" else "||") if isinstance(instruction.ty, wir.BoolType) else ("&" if op == "and" else "|")
            else:
                operator = operators[op]
            expression = f"({self.value(args[0])} {operator} {self.value(args[1])})"
        elif op in {"neg", "not"}:
            if len(args) != 1:
                raise NativeCodegenError(f"{op} expects one operand")
            expression = f"({'-' if op == 'neg' else '!'}{self.value(args[0])})"
        elif op == "call":
            if not args:
                raise NativeCodegenError("call requires a callee")
            expression = f"{self.value(args[0])}({', '.join(self.value(item) for item in args[1:])})"
        elif op == "str_concat":
            if len(args) != 2:
                raise NativeCodegenError("str_concat expects two operands")
            expression = f"format!(\"{{}}{{}}\", {self.value(args[0])}, {self.value(args[1])})"
        elif op == "field_get":
            if len(args) != 2 or not isinstance(args[1], str):
                raise NativeCodegenError("field_get expects a struct operand and field name")
            expression = f"{self.value(args[0])}.{_ident(args[1])}"
        elif op in {"struct_init", "make_struct"}:
            if not instruction.ty or not isinstance(instruction.ty, wir.StructType):
                raise NativeCodegenError("struct_init requires a concrete StructType result")
            fields = instruction.attrs.get("fields")
            if fields is None:
                fields = [name for name, _ in instruction.ty.fields]
            if len(fields) != len(args):
                raise NativeCodegenError("struct_init field/value count mismatch")
            pairs = ", ".join(f"{_ident(name)}: {self.value(arg)}" for name, arg in zip(fields, args))
            expression = f"{_ident(instruction.ty.name)} {{ {pairs} }}"
        elif op == "const":
            if len(args) != 1:
                raise NativeCodegenError("const expects one value")
            expression = self.value(args[0])
        else:
            raise NativeCodegenError(f"unsupported WIR instruction {instruction.op!r}")
        if instruction.result is None:
            raise NativeCodegenError(f"value instruction {op!r} has no result operand")
        if instruction.result.ty is None:
            raise NativeCodegenError(f"instruction result %{instruction.result.name} has no type")
        return f"let {_ident(instruction.result.name)}: {self.rust_type(instruction.result.ty)} = {expression};"

    def _function(self, function: wir.Function) -> str:
        visibility = "pub " if self.public else ""
        params = ", ".join(f"{_ident(param.name)}: {self.rust_type(param.ty)}"
                            for param in function.params)
        signature = f"{visibility}fn {_ident(function.name)}({params}) -> {self.rust_type(function.ret_type)}"
        if function.is_declaration:
            raise NativeCodegenError(f"Rust output cannot contain external declaration @{function.name} without ABI metadata")
        if len(function.blocks) != 1:
            raise NativeCodegenError(f"function @{function.name}: control-flow lowering is not supported by this backend")
        block = function.blocks[0]
        lines = [signature + " {"]
        for instruction in block.instructions:
            lines.append("    " + self._instruction(instruction))
        term = block.terminator
        if term is None:
            raise NativeCodegenError(f"function @{function.name}: missing block terminator")
        if term.op.casefold() != "ret":
            raise NativeCodegenError(f"function @{function.name}: unsupported terminator {term.op!r}")
        if len(term.args) == 0:
            if not isinstance(function.ret_type, wir.UnitType):
                raise NativeCodegenError(f"function @{function.name}: missing return value")
            lines.append("    return;")
        elif len(term.args) == 1:
            lines.append(f"    return {self.value(term.args[0])};")
        else:
            raise NativeCodegenError(f"function @{function.name}: ret expects zero or one operand")
        lines.append("}")
        return "\n".join(lines)

    def generate(self, module: wir.Module) -> str:
        if not isinstance(module, wir.Module):
            raise TypeError("generate expects a whisper_lang.ir.wir.Module")
        parts = ["// Generated by Whisper AOT native Rust backend."]
        if module.structs:
            for struct in module.structs.values():
                fields = ",\n".join(
                    f"    pub {_ident(name)}: {self.rust_type(field_type)}"
                    for name, field_type in struct.fields
                )
                parts.append("#[derive(Clone, Debug, PartialEq)]")
                parts.append(f"pub struct {_ident(struct.name)} {{\n{fields}\n}}")
        for global_var in module.globals:
            if global_var.init is None:
                raise NativeCodegenError(f"global @{global_var.name} has no constant initializer")
            if isinstance(global_var.ty, wir.StringType):
                raise NativeCodegenError("owned String globals are not supported")
            parts.append(f"pub static {_ident(global_var.name).upper()}: {self.rust_type(global_var.ty)} = {self.value(global_var.init)};")
        parts.extend(self._function(function) for function in module.functions.values())
        return "\n\n".join(parts) + "\n"

    def write(self, module: wir.Module, destination: str | Path) -> Path:
        path = Path(destination)
        source = self.generate(module)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
        return path


def generate_native(module: wir.Module) -> str:
    """Generate Rust source from a typed WIR module."""
    return NativeRustGenerator().generate(module)


__all__ = ["NativeCodegenError", "NativeRustGenerator", "generate_native"]


def main() -> int:
    i64 = wir.IntType(64, True)
    function = wir.Function("sum", [wir.Operand("left", i64), wir.Operand("right", i64)], i64)
    block = function.add_block("entry")
    result = wir.Operand("total", i64)
    block.add(wir.Instruction("add", result, (wir.Operand("left", i64),
                                               wir.Operand("right", i64)), ty=i64))
    block.add(wir.Instruction("ret", args=(result,)))
    module = wir.Module("smoke")
    module.add_function(function)
    source = generate_native(module)
    if "pub fn sum(left: i64, right: i64) -> i64" not in source:
        raise RuntimeError("native codegen smoke validation failed")
    print("WHISP-063_NATIVE_GEN_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
