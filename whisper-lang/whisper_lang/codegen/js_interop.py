"""WHISP-529: JS interop escape hatches (`js_raw` / `js_import`).

The validated splicing layer used by the WHISP-506 JS compiler:

* ``js_raw("...")`` emits its single string-literal argument verbatim
  (statement position, whole-value position, or nested inside a
  larger expression).
* ``js_import("spec")`` lowers to dynamic ``import()`` — fire-and-
  forget as a statement, ``await import()`` in value position.

Arguments must be exactly one non-empty string literal; anything
else (numbers, identifiers, extra arguments, empty strings) raises
``JsCompileError`` so escape hatches can never smuggle unvalidated
expressions into the output.
"""
from __future__ import annotations

import json
import re

from whisper_lang.cli.main import WhisperCLIError, _parse_expr
from whisper_lang.frontend.expr_parser import LiteralExpr

JS_RAW_RE = re.compile(r"^js_raw\s*\(")
JS_IMPORT_RE = re.compile(r"^js_import\s*\(")


class JsInteropError(ValueError):
    """Raised for invalid js_raw/js_import usage (compiler wraps as JsCompileError)."""


def string_literal_arg(args_text: str, fn_name: str) -> str:
    """Validate one string-literal argument; return its Python str value."""
    # Split on top-level commas without evaluating anything.
    parts, depth, current, in_str, quote = [], 0, [], False, ""
    i = 0
    while i < len(args_text):
        ch = args_text[i]
        if in_str:
            current.append(ch)
            if ch == "\\" and i + 1 < len(args_text):
                current.append(args_text[i + 1])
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
    if len(parts) != 1:
        raise JsInteropError(
            f"{fn_name} expects exactly one string-literal argument, got {len(parts)}")
    try:
        node = _parse_expr(parts[0])
    except (WhisperCLIError, SyntaxError, IndexError) as exc:
        raise JsInteropError(
            f"{fn_name} argument is not a string literal: {exc}") from exc
    if not (isinstance(node, LiteralExpr) and isinstance(node.value, str)):
        raise JsInteropError(
            f"{fn_name} argument must be a string literal, got {parts[0]!r}")
    if not node.value.strip():
        raise JsInteropError(f"{fn_name} argument must not be empty")
    return node.value


def escape_hatch_js(stripped: str) -> str | None:
    """Whole-expression js_raw/js_import -> JS source, or None."""
    match = JS_RAW_RE.match(stripped)
    if match and stripped.endswith(")"):
        raw = string_literal_arg(stripped[match.end():-1], "js_raw")
        return f"({raw})"
    match = JS_IMPORT_RE.match(stripped)
    if match and stripped.endswith(")"):
        spec = string_literal_arg(stripped[match.end():-1], "js_import")
        return f"(await import({json.dumps(spec)}))"
    return None


def raw_call_js(args_text: str) -> str:
    """Nested js_raw(...) -> parenthesised raw JS."""
    return f"({string_literal_arg(args_text, 'js_raw')})"


def import_call_js(args_text: str) -> str:
    """Nested/value-position js_import(...) -> (await import(...))."""
    spec = string_literal_arg(args_text, "js_import")
    return f"(await import({json.dumps(spec)}))"


def statement_js(callee: str, args_text: str) -> str | None:
    """Statement-position escape hatches; None for ordinary calls."""
    if callee == "js_raw":
        raw = string_literal_arg(args_text, "js_raw")
        return raw if raw.rstrip().endswith(";") else raw + ";"
    if callee == "js_import":
        spec = string_literal_arg(args_text, "js_import")
        return f"import({json.dumps(spec)});"
    return None


__all__ = [
    "JsInteropError", "JS_RAW_RE", "JS_IMPORT_RE", "string_literal_arg",
    "escape_hatch_js", "raw_call_js", "import_call_js", "statement_js",
]
