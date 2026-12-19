"""Native `.exe` codegen for `Option<T>`, `Some`/`None`, `??` and `?.` (WHISP-247).

Compiles Whisper's optional values to native Rust ``Option``:

    Some(x)            ->  Some(x)
    None               ->  None::<T>                     (always typed: Rust never has to guess)
    a ?? b             ->  a.unwrap_or_else(|| b)        b is T      -> T      (b is evaluated ONLY when a is None)
                           a.or_else(|| b)               b is Option -> Option<T>
    a?.field           ->  a.as_ref().map(|v| v.field.clone())            field: F        -> Option<F>
                           a.as_ref().and_then(|v| v.field.clone())       field: Option<F> -> Option<F>   (flattened)
    a?.method(args)    ->  map / and_then likewise
    match a { Some(x) => .., None => .. }

The generator works on TYPED expressions (``RustExpr`` = Rust text + a ``sema.types`` type) and checks Whisper's static
rules itself - a default of the wrong type, ``??`` on a non-Option, ``?.`` on a non-struct or an unknown field is a
``NativeOptionError`` at codegen time, never a rustc error message. Identifiers are validated and Rust keywords become raw
identifiers, strings are escaped, so no program text can inject code.
"""
from __future__ import annotations

import keyword
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from whisper_lang.sema import types as T  # noqa: E402


class NativeOptionError(ValueError):
    """The construct is ill-typed or cannot be compiled natively."""


_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RUST_KEYWORDS = {
    "as", "break", "const", "continue", "crate", "else", "enum", "extern", "false", "fn", "for", "if", "impl", "in", "let", "loop",
    "match", "mod", "move", "mut", "pub", "ref", "return", "static", "struct", "super", "trait", "true", "type", "unsafe", "use",
    "where", "while", "async", "await", "dyn", "abstract", "become", "box", "do", "final", "macro", "override", "priv", "typeof",
    "unsized", "virtual", "yield", "try",
}
_NO_RAW = {"self", "Self", "super", "crate"}   # these cannot be raw identifiers


def ident(name: str) -> str:
    """A safe Rust identifier for a Whisper name (raw identifier for Rust keywords)."""
    if not isinstance(name, str) or not _IDENT.match(name) or name == "_":
        raise NativeOptionError(f"invalid identifier {name!r}")
    if name in _NO_RAW:
        raise NativeOptionError(f"{name!r} cannot be used as a native identifier")
    return f"r#{name}" if name in _RUST_KEYWORDS else name


def rust_string(text: str) -> str:
    out = ['"']
    for ch in text:
        code = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif code < 0x20 or code == 0x7F or 0xD800 <= code <= 0xDFFF:
            if 0xD800 <= code <= 0xDFFF:
                raise NativeOptionError("lone surrogate in string literal")
            out.append(f"\\u{{{code:x}}}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def rust_type(ty: T.Type) -> str:
    if isinstance(ty, T.PrimitiveType):
        try:
            return {"Int": "i64", "Float": "f64", "Bool": "bool", "String": "String", "Unit": "()"}[ty.name]
        except KeyError:
            raise NativeOptionError(f"type {ty} has no native representation") from None
    if isinstance(ty, T.OptionType):
        return f"Option<{rust_type(ty.inner)}>"
    if isinstance(ty, T.ListType):
        return f"Vec<{rust_type(ty.element)}>"
    if isinstance(ty, T.TupleType):
        return "(" + ", ".join(rust_type(e) for e in ty.elements) + ("," if len(ty.elements) == 1 else "") + ")"
    if isinstance(ty, T.StructType):
        return ident(ty.name)
    raise NativeOptionError(f"type {ty} has no native representation")


@dataclass(frozen=True)
class RustExpr:
    """Rust source for an expression, together with its Whisper type."""
    code: str
    ty: T.Type

    def __str__(self) -> str:
        return self.code


class NativeOptionGenerator:
    # -- literals ------------------------------------------------------------------------------------------
    def int_lit(self, n: int) -> RustExpr:
        if isinstance(n, bool) or not isinstance(n, int) or not -(2 ** 63) <= n < 2 ** 63:
            raise NativeOptionError(f"integer literal out of i64 range: {n!r}")
        return RustExpr(f"({n}_i64)", T.INT)

    def float_lit(self, x: float) -> RustExpr:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or x != x or x in (float("inf"), float("-inf")):
            raise NativeOptionError(f"float literal must be finite: {x!r}")
        return RustExpr(f"({float(x)!r}_f64)", T.FLOAT)

    def bool_lit(self, b: bool) -> RustExpr:
        if not isinstance(b, bool):
            raise NativeOptionError(f"bool literal must be a bool: {b!r}")
        return RustExpr("true" if b else "false", T.BOOL)

    def string_lit(self, s: str) -> RustExpr:
        if not isinstance(s, str):
            raise NativeOptionError(f"string literal must be a str: {s!r}")
        return RustExpr(f"{rust_string(s)}.to_string()", T.STRING)

    def var(self, name: str, ty: T.Type) -> RustExpr:
        return RustExpr(ident(name), ty)

    # -- Option constructors ---------------------------------------------------------------------------------
    def some(self, value: RustExpr) -> RustExpr:
        self._expr(value, "Some argument")
        return RustExpr(f"Some({value.code})", T.OptionType(value.ty))

    def none(self, inner: T.Type) -> RustExpr:
        if not isinstance(inner, T.Type):
            raise NativeOptionError("None needs the Whisper type of its payload")
        return RustExpr(f"None::<{rust_type(inner)}>", T.OptionType(inner))

    # -- ?? -----------------------------------------------------------------------------------------------------
    def nullish(self, opt: RustExpr, default: RustExpr) -> RustExpr:
        """``opt ?? default``: the default is only evaluated when ``opt`` is None."""
        self._expr(opt, "left of ??")
        self._expr(default, "right of ??")
        if not isinstance(opt.ty, T.OptionType):
            raise NativeOptionError(f"left side of ?? must be an Option, found {opt.ty}")
        inner = opt.ty.inner
        if default.ty == inner:
            return RustExpr(f"{opt.code}.unwrap_or_else(|| {default.code})", inner)
        if isinstance(default.ty, T.OptionType) and default.ty.inner == inner:
            return RustExpr(f"{opt.code}.or_else(|| {default.code})", opt.ty)
        raise NativeOptionError(f"right side of ?? must be {inner} or Option<{inner}>, found {default.ty}")

    # -- ?. -----------------------------------------------------------------------------------------------------
    def optional_field(self, base: RustExpr, field: str) -> RustExpr:
        self._expr(base, "base of ?.")
        struct = self._struct_of(base)
        ftype = dict(struct.fields).get(field)
        if ftype is None:
            raise NativeOptionError(f"struct {struct.name} has no field {field!r}")
        access = f"v.{ident(field)}.clone()"
        if isinstance(ftype, T.OptionType):
            return RustExpr(f"{base.code}.as_ref().and_then(|v| {access})", ftype)
        return RustExpr(f"{base.code}.as_ref().map(|v| {access})", T.OptionType(ftype))

    def optional_call(self, base: RustExpr, method: str, args: Sequence[RustExpr], returns: T.Type) -> RustExpr:
        self._expr(base, "base of ?.")
        self._struct_of(base)
        for a in args:
            self._expr(a, "method argument")
        call = f"v.{ident(method)}({', '.join(a.code for a in args)})"
        if isinstance(returns, T.OptionType):
            return RustExpr(f"{base.code}.as_ref().and_then(|v| {call})", returns)
        return RustExpr(f"{base.code}.as_ref().map(|v| {call})", T.OptionType(returns))

    # -- tests & matching -----------------------------------------------------------------------------------------
    def is_some(self, opt: RustExpr) -> RustExpr:
        self._option(opt, "is_some")
        return RustExpr(f"{opt.code}.is_some()", T.BOOL)

    def is_none(self, opt: RustExpr) -> RustExpr:
        self._option(opt, "is_none")
        return RustExpr(f"{opt.code}.is_none()", T.BOOL)

    def expect(self, opt: RustExpr, message: str) -> RustExpr:
        """Explicit unwrap that aborts with ``message`` on None."""
        self._option(opt, "expect")
        return RustExpr(f"{opt.code}.expect({rust_string(message)})", opt.ty.inner)

    def match_option(self, scrutinee: RustExpr, bind: str, some_body: RustExpr, none_body: RustExpr) -> RustExpr:
        self._option(scrutinee, "match")
        if some_body.ty != none_body.ty:
            raise NativeOptionError(f"match arms must have the same type: {some_body.ty} vs {none_body.ty}")
        return RustExpr(f"match {scrutinee.code} {{ Some({ident(bind)}) => {some_body.code}, None => {none_body.code} }}", some_body.ty)

    # -- declarations & programs --------------------------------------------------------------------------------------
    def struct_declaration(self, struct: T.StructType) -> str:
        if not isinstance(struct, T.StructType):
            raise NativeOptionError("struct_declaration needs a StructType")
        body = "".join(f"    pub {ident(n)}: {rust_type(t)},\n" for n, t in struct.fields)
        return f"#[derive(Clone, Debug, PartialEq)]\npub struct {ident(struct.name)} {{\n{body}}}\n"

    def function(self, name: str, params: Sequence[tuple[str, T.Type]], returns: T.Type, body: RustExpr) -> str:
        self._expr(body, "function body")
        if body.ty != returns:
            raise NativeOptionError(f"function {name!r} returns {returns} but its body has type {body.ty}")
        sig = ", ".join(f"{ident(n)}: {rust_type(t)}" for n, t in params)
        return f"pub fn {ident(name)}({sig}) -> {rust_type(returns)} {{\n    {body.code}\n}}\n"

    def program(self, items: Sequence[str], main_lines: Sequence[str]) -> str:
        return ("#![allow(dead_code, unused_variables, unused_parens)]\n" + "\n".join(items) + "\nfn main() {\n"
                + "".join(f"    {l}\n" for l in main_lines) + "}\n")

    # -- helpers -----------------------------------------------------------------------------------------------------
    def _expr(self, e: object, what: str) -> None:
        if not isinstance(e, RustExpr):
            raise NativeOptionError(f"{what} must be a typed RustExpr, got {type(e).__name__}")

    def _option(self, e: RustExpr, what: str) -> None:
        self._expr(e, f"argument of {what}")
        if not isinstance(e.ty, T.OptionType):
            raise NativeOptionError(f"{what} needs an Option, found {e.ty}")

    def _struct_of(self, base: RustExpr) -> T.StructType:
        if not isinstance(base.ty, T.OptionType) or not isinstance(base.ty.inner, T.StructType):
            raise NativeOptionError(f"?. needs an Option of a struct, found {base.ty}")
        return base.ty.inner


# ----------------------------------------------------------------------------------------------- native build
@dataclass
class NativeRun:
    returncode: int
    stdout: str
    stderr: str
    exe: Path


def find_rustc() -> Optional[str]:
    return shutil.which("rustc")


def compile_and_run(source: str, workdir: Path, *, name: str = "prog", timeout: int = 120) -> NativeRun:
    """Compile Rust ``source`` into a standalone native executable and run it."""
    rustc = find_rustc()
    if rustc is None:
        raise NativeOptionError("rustc not found on PATH")
    workdir.mkdir(parents=True, exist_ok=True)
    src = workdir / f"{name}.rs"
    src.write_text(source, encoding="utf-8")
    exe = workdir / (f"{name}.exe" if sys.platform == "win32" else name)
    build = subprocess.run([rustc, "--edition", "2021", "-C", "opt-level=0", "-o", str(exe), str(src)],
                           capture_output=True, text=True, timeout=timeout)
    if build.returncode != 0:
        raise NativeOptionError(f"rustc rejected the generated program:\n{build.stderr[-1500:]}")
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=timeout)
    return NativeRun(run.returncode, run.stdout, run.stderr, exe)


__all__ = ["NativeOptionGenerator", "NativeOptionError", "RustExpr", "ident", "rust_string", "rust_type", "compile_and_run", "find_rustc",
           "NativeRun"]
