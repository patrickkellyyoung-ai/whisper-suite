"""WHISP-506: Whisper (.wh) -> clean ES2022 JavaScript compiler.

Compiles the subset the standalone toolchain parses
(``frontend.parser`` programs: ``fn`` definitions, ``let``/``var``,
assignments and compound assignments, ``return``, and call
statements such as ``print(...)``) into readable ES2022 JavaScript:

* ``let`` -> ``const``, ``var`` -> ``let``, ``fn`` -> ``function``
* ``print(x)`` -> ``console.log(x)``
* ``and``/``or`` -> ``&&``/``||``, ``==``/``!=`` -> ``===``/``!==``,
  ``??`` stays ``??``, ``**``/``%`` map directly
* pipe ``a |> f`` -> ``f(a)`` (right side must be a plain name)
* ``none``/``None`` -> ``null``; strings emitted as JSON literals

Constructs outside the subset — ``import``/``pyimport`` statements,
``struct`` declarations, member/call expressions inside larger
expressions — raise :class:`JsCompileError` naming the construct;
nothing is silently mistranspiled. ``whisper build --js`` drives
this compiler from the CLI.

Escape hatches (WHISP-529): ``js_raw("...")`` splices a validated
string literal into the output verbatim (statement or expression
position), and ``js_import("spec")`` lowers to dynamic ``import()``
(``await import()`` in value position; the output is annotated as an
ES module). Non-literal or empty arguments are typed errors.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from whisper_lang.cli.main import WhisperCLIError, _parse_expr
from whisper_lang.frontend.expr_parser import BinaryExpr, IdentExpr, LiteralExpr, UnaryExpr
from whisper_lang.frontend.parser import (
    ExprStmt,
    FnDef,
    ImportStmt,
    ModuleAST,
    ReturnStmt,
    parse_program,
)
from whisper_lang.frontend.stmt_parser import AssignStmt, VarDeclStmt

_BIN_OPS = {
    "+": "+", "-": "-", "*": "*", "/": "/", "%": "%", "**": "**",
    "==": "===", "!=": "!==", "<": "<", "<=": "<=", ">": ">", ">=": ">=",
    "and": "&&", "or": "||", "??": "??",
}

_CALL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)\s*\((.*)\)\s*$", re.DOTALL)


class JsCompileError(ValueError):
    pass


def _literal_js(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise JsCompileError(f"non-finite numeric literal {value!r} has no JS form")
        text = repr(value)
        return text if ("e" in text or "." in text) else text + ".0"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    raise JsCompileError(f"unsupported literal {value!r}")


def compile_expr(node) -> str:
    """Whisper expression AST (cli subset) -> JS expression source."""
    if isinstance(node, LiteralExpr):
        return _literal_js(node.value)
    if isinstance(node, IdentExpr):
        if node.name in ("none", "None", "null"):
            return "null"
        if node.name in ("true", "True"):
            return "true"
        if node.name in ("false", "False"):
            return "false"
        return node.name
    if isinstance(node, UnaryExpr):
        inner = compile_expr(node.operand)
        if node.op in ("not", "!"):
            return f"(!{inner})"
        if node.op in ("-", "+"):
            return f"({node.op}{inner})"
        raise JsCompileError(f"unsupported unary operator {node.op!r}")
    if isinstance(node, BinaryExpr):
        if node.op == "|>":
            if not isinstance(node.right, IdentExpr):
                raise JsCompileError(
                    "pipe |> target must be a plain function name in the JS subset")
            return f"{node.right.name}({compile_expr(node.left)})"
        js_op = _BIN_OPS.get(node.op)
        if js_op is None:
            raise JsCompileError(f"unsupported operator {node.op!r} for JS compilation")
        return f"({compile_expr(node.left)} {js_op} {compile_expr(node.right)})"
    raise JsCompileError(f"unsupported expression node {type(node).__name__}")


_CALL_SCAN_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_.]*)\s*\(")


def _extract_calls(source: str) -> tuple[str, dict[str, str]]:
    """Replace innermost ``name(args)`` calls with placeholder identifiers.

    The subset expression parser has no call nodes; extracting calls
    (recursively compiled) as placeholders lets the rest parse with
    the stock grammar. String literals are skipped while scanning.
    """
    placeholders: dict[str, str] = {}
    text = source
    while True:
        # Find the first '(' that closes before any nested '(' opens.
        target = None
        i = 0
        in_str, quote = False, ""
        while i < len(text):
            ch = text[i]
            if in_str:
                if ch == "\\":
                    i += 2
                    continue
                if ch == quote:
                    in_str = False
                i += 1
                continue
            if ch in ("\"", "'"):
                in_str, quote = True, ch
                i += 1
                continue
            if ch == "(":
                m = _CALL_SCAN_RE.search(text, max(0, i - 64))
                if m and m.end() - 1 == i:
                    # find matching close with no nested '(' before it
                    depth, j, inner_str, inner_quote = 1, i + 1, False, ""
                    nested = False
                    while j < len(text) and depth:
                        cj = text[j]
                        if inner_str:
                            if cj == "\\":
                                j += 2
                                continue
                            if cj == inner_quote:
                                inner_str = False
                        elif cj in ("\"", "'"):
                            inner_str, inner_quote = True, cj
                        elif cj == "(":
                            nested = True
                            break
                        elif cj == ")":
                            depth = 0
                            break
                        j += 1
                    if not nested and j < len(text) and text[j] == ")":
                        target = (m.start(1), j + 1, m.group(1), text[i + 1:j])
                        break
                # not a call paren or has nesting: keep scanning inside
            i += 1
        if target is None:
            return text, placeholders
        start, end, callee, args_text = target
        if callee == "js_raw":
            compiled = f"({_string_literal_arg(args_text, 'js_raw')})"
        elif callee == "js_import":
            spec = _string_literal_arg(args_text, "js_import")
            compiled = f"(await import({json.dumps(spec)}))"
        else:
            args = [_parse_expr_js(a) for a in _split_args(args_text)]
            js_callee = "console.log" if callee == "print" else callee
            compiled = f"{js_callee}({', '.join(args)})"
        key = f"__whisp_call_{len(placeholders)}__"
        placeholders[key] = compiled
        text = text[:start] + key + text[end:]


def _string_literal_arg(args_text: str, fn_name: str) -> str:
    """Validate a js_raw/js_import argument via the WHISP-529 interop module."""
    from whisper_lang.codegen.js_interop import JsInteropError, string_literal_arg
    try:
        return string_literal_arg(args_text, fn_name)
    except JsInteropError as exc:
        raise JsCompileError(str(exc)) from exc


def _escape_hatch_js(stripped: str) -> str | None:
    """Whole-expression js_raw/js_import, or None if not an escape hatch."""
    from whisper_lang.codegen.js_interop import JsInteropError, escape_hatch_js
    try:
        return escape_hatch_js(stripped)
    except JsInteropError as exc:
        raise JsCompileError(str(exc)) from exc


def _parse_expr_js(source: str) -> str:
    hatch = _escape_hatch_js(source.strip())
    if hatch is not None:
        return hatch
    substituted, placeholders = _extract_calls(source)
    try:
        node = _parse_expr(substituted)
    except (WhisperCLIError, SyntaxError, IndexError) as exc:
        raise JsCompileError(f"syntax error in expression {source!r}: {exc}") from exc
    js = compile_expr(node)
    for key, compiled in placeholders.items():
        js = js.replace(key, f"({compiled})")
    return js


def _split_args(text: str) -> list[str]:
    parts, depth, current, in_str, quote = [], 0, [], False, ""
    i = 0
    while i < len(text):
        ch = text[i]
        if in_str:
            current.append(ch)
            if ch == "\\" and i + 1 < len(text):
                current.append(text[i + 1])
                i += 2
                continue
            if ch == quote:
                in_str = False
        elif ch in ("\"", "'"):
            in_str, quote = True, ch
            current.append(ch)
        elif ch in "([{":
            depth += 1
            current.append(ch)
        elif ch in ")]}":
            depth -= 1
            current.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
        i += 1
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _compile_call_statement(raw: str) -> str:
    match = _CALL_RE.match(raw.strip())
    if not match:
        raise JsCompileError(
            f"unsupported statement for JS compilation: {raw.strip()!r}")
    callee, args_text = match.group(1), match.group(2)
    if callee == "js_raw":
        raw = _string_literal_arg(args_text, "js_raw")
        return raw if raw.rstrip().endswith(";") else raw + ";"
    if callee == "js_import":
        spec = _string_literal_arg(args_text, "js_import")
        return f"import({json.dumps(spec)});"
    args = [_parse_expr_js(a) for a in _split_args(args_text)]
    js_callee = "console.log" if callee == "print" else callee
    return f"{js_callee}({', '.join(args)});"


def _compile_statement(stmt, *, in_function: bool, indent: str) -> list[str]:
    if isinstance(stmt, VarDeclStmt):
        keyword = "let" if stmt.mutable else "const"
        return [f"{indent}{keyword} {stmt.name} = {_parse_expr_js(stmt.value_expr)};"]
    if isinstance(stmt, AssignStmt):
        return [f"{indent}{stmt.target} {stmt.op} {_parse_expr_js(stmt.value_expr)};"]
    if isinstance(stmt, ReturnStmt):
        if not in_function:
            raise JsCompileError("return outside a function cannot compile to JS")
        return [f"{indent}return {_parse_expr_js(stmt.expr)};"]
    if isinstance(stmt, ExprStmt):
        return [indent + _compile_call_statement(stmt.expr)]
    if isinstance(stmt, ImportStmt):
        raise JsCompileError(
            "import statements are outside the JS subset; bundle them "
            "separately or inline the imported code")
    raise JsCompileError(f"unsupported statement {type(stmt).__name__} for JS compilation")


def _param_name(raw: str) -> str:
    name = raw.split(":", 1)[0].strip()
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise JsCompileError(f"unsupported parameter {raw!r}")
    return name


def compile_module(ast: ModuleAST, *, source_name: str = "<whisper>",
                   auto_main: bool = True, dce: bool = False, exports=()) -> str:
    """Compile a parsed Whisper ModuleAST to ES2022 JavaScript text."""
    if dce:
        from whisper_lang.codegen.dce_pass import eliminate_functions
        roots = ("main",) if auto_main and any(fn.name == "main" for fn in ast.functions) else None
        ast = eliminate_functions(ast, entrypoints=roots, exports=exports).module
    if getattr(ast, "structs", None):
        raise JsCompileError(
            "struct declarations are outside the JS subset (WHISP-507 adds codegen for them)")
    lines = [
        f"// Generated by Whisper JS compiler (WHISP-506) from {source_name}.",
        "// Whisper -> clean ES2022 JavaScript. Do not edit by hand.",
        "",
    ]
    for fn in ast.functions:
        if not isinstance(fn, FnDef):
            raise JsCompileError(f"unsupported top-level item {type(fn).__name__}")
        params = ", ".join(_param_name(p) for p in fn.params)
        lines.append(f"function {fn.name}({params}) {{")
        for stmt in fn.body:
            lines.extend(_compile_statement(stmt, in_function=True, indent="  "))
        lines.append("}")
        lines.append("")
    for stmt in ast.statements:
        lines.extend(_compile_statement(stmt, in_function=False, indent=""))
    if auto_main and any(getattr(fn, "name", None) == "main" for fn in ast.functions):
        # Convention: a Whisper program's `main` is its entry point.
        lines.append("main();")
    return _finish_js("\n".join(lines).rstrip() + "\n")


def _finish_js(js: str) -> str:
    """Annotate output that uses top-level await (js_import) as an ES module."""
    note = "// ES module: uses top-level await (load as .mjs or <script type=\"module\">)."
    if "await import(" in js and note not in js:
        head, _, tail = js.partition("\n")
        return head + "\n" + note + "\n" + tail
    return js


def _exit_js(code_expr: str) -> str:
    return ('(typeof process !== "undefined" ? process.exit(' + code_expr +
            ') : (() => { throw new Error("exit " + (' + code_expr + ')); })());')


def compile_flat(source: str, *, source_name: str = "<whisper>") -> str:
    """Compile a flat (no ``fn`` blocks) subset program line by line.

    Mirrors the CLI subset transpiler's line classification: comments,
    ``print(...)``, ``assert``, ``exit``, ``let``/``var``/assignments
    (via stmt_parser), top-level ``return`` -> exit(0), and bare
    expression/call statements. Block starters are refused typed.
    """
    from whisper_lang.frontend.stmt_parser import parse_statement

    lines = [
        f"// Generated by Whisper JS compiler (WHISP-506) from {source_name} (flat subset).",
        "// Whisper -> clean ES2022 JavaScript. Do not edit by hand.",
        "",
    ]
    for lineno, raw in enumerate(source.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("#") or stripped.startswith("//"):
            lines.append(f"// {stripped.lstrip('#/ ').rstrip()}")
            continue
        if raw[:1] in (" ", "\t"):
            raise JsCompileError(
                f"line {lineno}: indented/block code is outside the flat JS subset")
        first = stripped.split(None, 1)[0].rstrip(":")
        if first in ("fn", "if", "elif", "else", "while", "for", "match",
                     "struct", "enum", "import", "from", "pyimport"):
            raise JsCompileError(
                f"line {lineno}: block construct {first!r} is outside the flat JS subset")
        if stripped.startswith("print(") and stripped.endswith(")"):
            lines.append("console.log(" +
                         ", ".join(_parse_expr_js(a) for a in
                                   _split_args(stripped[len("print("):-1])) + ");")
            continue
        if stripped.startswith("assert "):
            expr = _parse_expr_js(stripped[len("assert "):])
            lines.append(f'if (!({expr})) throw new Error("assertion failed (line {lineno})");')
            continue
        if stripped == "exit" or stripped.startswith("exit("):
            inner = stripped[len("exit"):]
            code = _parse_expr_js(inner[1:-1]) if inner.startswith("(") else "0"
            lines.append(_exit_js(code))
            continue
        if stripped == "return" or stripped.startswith("return "):
            lines.append(_exit_js("0"))
            continue
        try:
            stmt = parse_statement(stripped)
        except SyntaxError:
            stmt = None
        if stmt is not None:
            lines.extend(_compile_statement(stmt, in_function=False, indent=""))
            continue
        if _CALL_RE.match(stripped):
            lines.append(_compile_call_statement(stripped))
            continue
        lines.append(f"{_parse_expr_js(stripped)};")
    return _finish_js("\n".join(lines).rstrip() + "\n")


def compile_source(source: str, *, source_name: str = "<whisper>",
                   auto_main: bool = True, dce: bool = False, exports=()) -> str:
    """Compile .wh source text to ES2022 JavaScript.

    Sources with top-level ``fn`` blocks take the ModuleAST path;
    flat subset programs take the line-based path (mirroring
    ``whisper build``'s Python transpiler scope).
    """
    has_fn = any(line.strip().startswith("fn ") for line in source.splitlines())
    if not has_fn:
        return compile_flat(source, source_name=source_name)
    try:
        ast = parse_program(source)
    except SyntaxError as exc:
        raise JsCompileError(f"syntax error: {exc}") from exc
    return compile_module(ast, source_name=source_name, auto_main=auto_main, dce=dce, exports=exports)


def compile_file(source_path, dest_path=None) -> Path:
    src = Path(source_path)
    if not src.is_file():
        raise JsCompileError(f"source file not found: {src}")
    js = compile_source(src.read_text(encoding="utf-8"), source_name=src.name)
    dest = Path(dest_path) if dest_path else src.with_suffix(".js")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(js, encoding="utf-8")
    return dest


__all__ = [
    "JsCompileError", "compile_expr", "compile_module", "compile_source",
    "compile_file",
]
