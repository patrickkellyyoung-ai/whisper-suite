"""C ABI export of `.wh` integer functions as a native shared library (WHISP2-093-R2).

A `.wh` function marked `@export` with the signature

    @export
    fn add(a: i64, b: i64) -> i64:
        return a + b * 2

is compiled into a C-callable symbol. The export surface is deliberately narrow:

  * parameters and return type are i64 only;
  * the body is a single `return <expr>`, where <expr> uses integer literals,
    parameters, unary minus, + - * / %, and parentheses;
  * arithmetic wraps on overflow, `/` and `%` truncate toward zero (C semantics),
    and division or remainder by zero returns 0, so no panic can cross the FFI
    boundary.

`build(source, outdir)` writes:
  wh_exports.rs   the Rust cdylib source (#[no_mangle] extern "C" wrappers),
  wh_exports.h    the matching C prototypes,
  wh_exports.dll  (or libwh_exports.so on Linux), built with rustc.

Run with no arguments for the self-check, which builds a sample library, calls it
through ctypes and prints WHISP2_093_OK. Run `build <file.wh> <outdir>` to export.
"""
from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

PASS_TOKEN = "WHISP2_093_OK"
I64_MIN = -(2 ** 63)
I64_MAX = 2 ** 63 - 1

_RUST_RESERVED = {
    "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else",
    "enum", "extern", "false", "fn", "for", "if", "impl", "in", "let", "loop",
    "match", "mod", "move", "mut", "pub", "ref", "return", "self", "static", "struct",
    "super", "trait", "true", "type", "unsafe", "use", "where", "while", "abstract",
    "become", "box", "do", "final", "macro", "override", "priv", "typeof", "unsized",
    "virtual", "yield", "try", "gen", "main",
}
_FN_RE = re.compile(r"^fn\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*->\s*(\w+)\s*:$")
_PARAM_RE = re.compile(r"^([A-Za-z_]\w*)\s*:\s*(\w+)$")
_TOKEN_RE = re.compile(r"\s*(?:(\d+)|([A-Za-z_]\w*)|([-+*/%()]))")


class ExportError(ValueError):
    """Raised for `.wh` sources or expressions outside the exportable subset."""


class BuildError(RuntimeError):
    """Raised when rustc is missing or rejects the generated source."""


@dataclass(frozen=True)
class Export:
    name: str
    params: tuple[str, ...]
    expr: str
    tree: tuple


@dataclass(frozen=True)
class BuildResult:
    library: Path
    header: Path
    rust_source: Path


# ---- expression subset -------------------------------------------------------

def _tokenize(expr: str) -> list[tuple[str, object]]:
    tokens: list[tuple[str, object]] = []
    pos = 0
    text = expr.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m or m.end() == pos:
            if text[pos:].strip() == "":
                break
            raise ExportError(f"unsupported character in expression: {text[pos:].strip()[:1]!r}")
        pos = m.end()
        number, name, symbol = m.group(1), m.group(2), m.group(3)
        if number is not None:
            value = int(number)
            if value > I64_MAX:
                raise ExportError(f"integer literal {number} does not fit in i64")
            tokens.append(("int", value))
        elif name is not None:
            tokens.append(("name", name))
        else:
            tokens.append(("op", symbol))
    return tokens


class _Parser:
    def __init__(self, tokens: list, params: tuple[str, ...]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.params = set(params)

    def _peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _take(self):
        tok = self._peek()
        self.pos += 1
        return tok

    def parse(self) -> tuple:
        if not self.tokens:
            raise ExportError("empty return expression")
        node = self._expr()
        if self._peek() is not None:
            raise ExportError(f"unexpected token {self._peek()[1]!r}")
        return node

    def _expr(self) -> tuple:
        node = self._term()
        while self._peek() in (("op", "+"), ("op", "-")):
            op = self._take()[1]
            node = ("bin", op, node, self._term())
        return node

    def _term(self) -> tuple:
        node = self._unary()
        while self._peek() in (("op", "*"), ("op", "/"), ("op", "%")):
            op = self._take()[1]
            node = ("bin", op, node, self._unary())
        return node

    def _unary(self) -> tuple:
        if self._peek() == ("op", "-"):
            self._take()
            return ("neg", self._unary())
        return self._atom()

    def _atom(self) -> tuple:
        tok = self._take()
        if tok is None:
            raise ExportError("expression ends early")
        kind, value = tok
        if kind == "int":
            return ("int", value)
        if kind == "name":
            if value not in self.params:
                raise ExportError(f"unknown name {value!r} (only parameters are allowed)")
            return ("var", value)
        if tok == ("op", "("):
            node = self._expr()
            if self._take() != ("op", ")"):
                raise ExportError("missing closing parenthesis")
            return node
        raise ExportError(f"unexpected token {value!r}")


def parse_expression(expr: str, params: tuple[str, ...]) -> tuple:
    return _Parser(_tokenize(expr), params).parse()


# ---- .wh source -> exports ---------------------------------------------------

def _check_identifier(name: str, what: str) -> None:
    if not re.fullmatch(r"[A-Za-z_]\w*", name):
        raise ExportError(f"{what} {name!r} is not a valid identifier")
    if name in _RUST_RESERVED or name.startswith("wh_"):
        raise ExportError(f"{what} {name!r} collides with a reserved Rust or generated name")


def parse_exports(source: str) -> list[Export]:
    if not isinstance(source, str):
        raise ExportError("source must be text")
    lines = source.splitlines()
    exports: list[Export] = []
    seen: set[str] = set()
    i = 0
    while i < len(lines):
        if lines[i].strip() != "@export":
            i += 1
            continue
        j = i + 1
        while j < len(lines) and (lines[j].strip() == "" or lines[j].strip().startswith("#")):
            j += 1
        if j >= len(lines) or not lines[j].startswith("fn "):
            raise ExportError(f"line {i + 1}: @export must be followed by a top-level fn")
        header = lines[j].strip()
        m = _FN_RE.match(header)
        if not m:
            raise ExportError(f"line {j + 1}: unsupported function signature: {header}")
        name, raw_params, ret = m.group(1), m.group(2), m.group(3)
        if ret != "i64":
            raise ExportError(f"line {j + 1}: exported functions must return i64, not {ret}")
        params: list[str] = []
        if raw_params.strip():
            for piece in raw_params.split(","):
                pm = _PARAM_RE.match(piece.strip())
                if not pm:
                    raise ExportError(f"line {j + 1}: bad parameter {piece.strip()!r}")
                if pm.group(2) != "i64":
                    raise ExportError(f"line {j + 1}: parameter {pm.group(1)!r} must be i64")
                _check_identifier(pm.group(1), "parameter")
                if pm.group(1) in params:
                    raise ExportError(f"line {j + 1}: duplicate parameter {pm.group(1)!r}")
                params.append(pm.group(1))
        _check_identifier(name, "function")
        if name in seen:
            raise ExportError(f"duplicate export {name!r}")
        seen.add(name)
        body: list[tuple[int, str]] = []
        k = j + 1
        while k < len(lines):
            text = lines[k]
            stripped = text.strip()
            if stripped == "" or stripped.startswith("#"):
                k += 1
                continue
            if not text.startswith((" ", "\t")):
                break
            body.append((k + 1, stripped))
            k += 1
        if len(body) != 1 or not body[0][1].startswith("return "):
            raise ExportError(f"line {j + 1}: export {name!r} must have a single `return <expr>` body")
        expr = body[0][1][len("return "):].strip()
        tree = parse_expression(expr, tuple(params))
        exports.append(Export(name, tuple(params), expr, tree))
        i = k
    if not exports:
        raise ExportError("no @export functions found")
    return exports


# ---- code generation -----------------------------------------------------------

_PRELUDE = """\
#![allow(clippy::all)]
// Generated by whisper_lang swarm_sdk/wh_c_abi.py. Arithmetic wraps; division and
// remainder by zero return 0 so no panic crosses the C boundary.
fn wh_add(a: i64, b: i64) -> i64 { a.wrapping_add(b) }
fn wh_sub(a: i64, b: i64) -> i64 { a.wrapping_sub(b) }
fn wh_mul(a: i64, b: i64) -> i64 { a.wrapping_mul(b) }
fn wh_div(a: i64, b: i64) -> i64 { if b == 0 { 0 } else { a.wrapping_div(b) } }
fn wh_rem(a: i64, b: i64) -> i64 { if b == 0 { 0 } else { a.wrapping_rem(b) } }
fn wh_neg(a: i64) -> i64 { a.wrapping_neg() }
"""

_OP_HELPER = {"+": "wh_add", "-": "wh_sub", "*": "wh_mul", "/": "wh_div", "%": "wh_rem"}


def _rust_expr(node: tuple) -> str:
    kind = node[0]
    if kind == "int":
        return f"({node[1]}_i64)"
    if kind == "var":
        return node[1]
    if kind == "neg":
        return f"wh_neg({_rust_expr(node[1])})"
    if kind == "bin":
        return f"{_OP_HELPER[node[1]]}({_rust_expr(node[2])}, {_rust_expr(node[3])})"
    raise ExportError(f"unknown node {kind!r}")


def emit_rust(exports: list[Export]) -> str:
    parts = [_PRELUDE]
    for exp in exports:
        args = ", ".join(f"{p}: i64" for p in exp.params)
        parts.append(
            f"#[no_mangle]\npub extern \"C\" fn {exp.name}({args}) -> i64 {{\n"
            f"    {_rust_expr(exp.tree)}\n}}\n"
        )
    return "\n".join(parts)


def emit_header(exports: list[Export]) -> str:
    lines = [
        "/* Generated by whisper_lang swarm_sdk/wh_c_abi.py. */",
        "#ifndef WH_EXPORTS_H",
        "#define WH_EXPORTS_H",
        "#include <stdint.h>",
        "#ifdef __cplusplus",
        "extern \"C\" {",
        "#endif",
    ]
    for exp in exports:
        args = ", ".join(f"int64_t {p}" for p in exp.params) or "void"
        lines.append(f"int64_t {exp.name}({args});")
    lines += ["#ifdef __cplusplus", "}", "#endif", "#endif", ""]
    return "\n".join(lines)


def library_name() -> str:
    if sys.platform.startswith("win"):
        return "wh_exports.dll"
    if sys.platform == "darwin":
        return "libwh_exports.dylib"
    return "libwh_exports.so"


def build(source: str, outdir: str | Path, rustc: Optional[str] = None) -> BuildResult:
    exports = parse_exports(source)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    compiler = rustc or shutil.which("rustc")
    if not compiler:
        raise BuildError("rustc was not found on PATH")
    rust_path = out / "wh_exports.rs"
    header_path = out / "wh_exports.h"
    lib_path = out / library_name()
    rust_path.write_text(emit_rust(exports), encoding="utf-8")
    header_path.write_text(emit_header(exports), encoding="utf-8")
    try:
        run = subprocess.run(
            [compiler, "--edition", "2021", "--crate-type", "cdylib", "-C", "opt-level=2",
             "-o", str(lib_path), str(rust_path)],
            capture_output=True, text=True, check=False, timeout=300,
        )
    except OSError as exc:
        raise BuildError(f"could not run rustc at {compiler!r}: {exc}") from exc
    if run.returncode != 0 or not lib_path.exists():
        tail = "\n".join(run.stderr.strip().splitlines()[-8:])
        raise BuildError(f"rustc failed (exit {run.returncode}):\n{tail}")
    return BuildResult(lib_path, header_path, rust_path)


def load(library: Path, exports: list[Export]) -> dict:
    """Open the built library and return {name: callable} with ctypes signatures set."""
    lib = ctypes.CDLL(str(library))
    table = {}
    for exp in exports:
        fn = getattr(lib, exp.name)
        fn.argtypes = [ctypes.c_int64] * len(exp.params)
        fn.restype = ctypes.c_int64
        table[exp.name] = fn
    return table


# ---- Python reference for the same semantics ----------------------------------

def _wrap(x: int) -> int:
    return ((x + 2 ** 63) % 2 ** 64) - 2 ** 63


def evaluate(node: tuple, env: dict) -> int:
    kind = node[0]
    if kind == "int":
        return _wrap(node[1])
    if kind == "var":
        return env[node[1]]
    if kind == "neg":
        return _wrap(-evaluate(node[1], env))
    a = evaluate(node[2], env)
    b = evaluate(node[3], env)
    op = node[1]
    if op == "+":
        return _wrap(a + b)
    if op == "-":
        return _wrap(a - b)
    if op == "*":
        return _wrap(a * b)
    if b == 0:
        return 0
    q = abs(a) // abs(b)
    if (a < 0) != (b < 0):
        q = -q
    if op == "/":
        return _wrap(q)
    return _wrap(a - b * q)


# ---- self-check --------------------------------------------------------------

_SAMPLE = """\
# sample exports for the self-check
@export
fn add(a: i64, b: i64) -> i64:
    return a + b * 2

@export
fn quotient(a: i64, b: i64) -> i64:
    return a / b

@export
fn remainder(a: i64, b: i64) -> i64:
    return (a % b) - -3

@export
fn constant() -> i64:
    return 40 + 2
"""


def _self_check() -> None:
    exports = parse_exports(_SAMPLE)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        built = build(_SAMPLE, tmp)
        table = load(built.library, exports)
        assert table["add"](1, 2) == 5
        assert table["quotient"](-7, 2) == -3
        assert table["remainder"](-7, 2) == 2
        assert table["constant"]() == 42
    print(PASS_TOKEN + ": C ABI export built with rustc and called through ctypes")


def main(argv: Optional[list[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        _self_check()
        return 0
    if len(args) == 3 and args[0] == "build":
        source = Path(args[1]).read_text(encoding="utf-8")
        result = build(source, args[2])
        print(f"library: {result.library}\nheader: {result.header}")
        return 0
    raise SystemExit("usage: wh_c_abi.py [build <file.wh> <outdir>]")


if __name__ == "__main__":
    raise SystemExit(main())
