"""WHISP-241: Native .exe string methods & format! interpolation."""

from __future__ import annotations

import re
from typing import List


def emit_string_method(expr: str, method: str, args: List[str] | None = None) -> str:
    args = args or []
    if method == "trim":
        return f"{expr}.trim().to_string()"
    if method == "to_upper":
        return f"{expr}.to_uppercase()"
    if method == "to_lower":
        return f"{expr}.to_lowercase()"
    if method == "contains" and len(args) == 1:
        return f"{expr}.contains({args[0]})"
    if method == "replace" and len(args) == 2:
        return f"{expr}.replace({args[0]}, {args[1]})"
    if method == "split" and len(args) == 1:
        return f"{expr}.split({args[0]}).map(|s| s.to_string()).collect::<Vec<String>>()"
    raise ValueError(f"Unsupported string method or arity: {method}({args})")


def emit_format_interpolation(template: str) -> str:
    vars_found: List[str] = []

    def _repl(match: re.Match[str]) -> str:
        vars_found.append(match.group(1))
        return "{}"

    fmt_str = re.sub(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", _repl, template)
    if not vars_found:
        return f'"{fmt_str}".to_string()'
    args_str = ", ".join(vars_found)
    return f'format!("{fmt_str}", {args_str})'
