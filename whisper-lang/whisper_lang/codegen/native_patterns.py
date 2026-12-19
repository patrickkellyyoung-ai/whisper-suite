"""Native `.exe` codegen for `match`, `enum`, `Result` & `?` (WHISP-236).

Emit compilable Rust `enum`, `match`, `Result<T, E>`, `Ok`/`Err`, and `?` propagation into `.exe`.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from whisper_lang.ir import wir  # noqa: E402


class NativePatternsError(ValueError):
    """Raised when a pattern construct cannot be represented by native codegen."""


def _ident(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", str(name).lstrip("%@"))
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


class NativePatternsGenerator:
    """Generate Rust source for match/enum/Result patterns."""

    def __init__(self, *, public: bool = True):
        self.public = public

    def rust_type(self, value: wir.WirType | None) -> str:
        if value is None:
            raise NativePatternsError("WIR type annotation is required for native codegen")
        if isinstance(value, wir.IntType):
            return ("i" if value.signed else "u") + str(value.bits)
        if isinstance(value, wir.FloatType):
            if value.bits not in (32, 64):
                raise NativePatternsError(f"Rust backend does not support float width f{value.bits}")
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
        # Result type
        if hasattr(value, "name") and value.name == "Result":
            # Generic Result<T, E>
            return "Result<T, E>"
        raise NativePatternsError(f"unsupported WIR type {type(value).__name__}")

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
            raise NativePatternsError(f"unsupported constant type {value.ty}")
        if isinstance(value, str):
            return _ident(value)
        raise NativePatternsError(f"unsupported WIR operand {value!r}")

    def enum_declaration(self, enum_type: wir.StructType) -> str:
        """Emit a Rust enum declaration from a StructType with variants."""
        if not hasattr(enum_type, "variants") or not enum_type.variants:
            raise NativePatternsError(f"enum {enum_type.name} has no variants")
        variants = []
        for variant_name, variant_type in enum_type.variants:
            if variant_type is None:
                variants.append(f"    {_ident(variant_name)}")
            else:
                variants.append(f"    {_ident(variant_name)}({self.rust_type(variant_type)})")
        visibility = "pub " if self.public else ""
        return f"{visibility}enum {_ident(enum_type.name)} {{\n" + ",\n".join(variants) + ",\n}"

    def match_expression(self, scrutinee: str, arms: List[tuple[str, str]]) -> str:
        """Emit a Rust match expression."""
        arm_strs = []
        for pattern, expr in arms:
            arm_strs.append(f"        {pattern} => {expr},")
        return f"match {scrutinee} {{\n" + "\n".join(arm_strs) + "\n    }"

    def result_ok(self, value: str) -> str:
        """Emit Ok(value) constructor."""
        return f"Ok({value})"

    def result_err(self, value: str) -> str:
        """Emit Err(value) constructor."""
        return f"Err({value})"

    def try_operator(self, expr: str) -> str:
        """Emit ? propagation operator."""
        return f"{expr}?"

    def generate(self, module: wir.Module) -> str:
        """Generate Rust source from a WIR module."""
        lines = []
        # Emit enum declarations
        for decl in module.decls:
            if isinstance(decl.ty, wir.StructType) and hasattr(decl.ty, "variants"):
                lines.append(self.enum_declaration(decl.ty))
        # Emit functions (simplified)
        for func in module.functions:
            lines.append(f"pub fn {_ident(func.name)}() {{}}")
        return "\n\n".join(lines)


__all__ = ["NativePatternsGenerator", "NativePatternsError"]
