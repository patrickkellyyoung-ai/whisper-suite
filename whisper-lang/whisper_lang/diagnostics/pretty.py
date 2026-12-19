"""WHISP-220: Rust-style rich diagnostics with source snippets & fix-it hints."""
from __future__ import annotations

import difflib
from dataclasses import dataclass


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str
    line: int
    column: int
    length: int = 1
    hint: str | None = None
    severity: str = "error"


def suggest_identifier(unknown: str, candidates: list[str] | set[str], cutoff: float = 0.6) -> str | None:
    """Return a fuzzy 'did you mean?' suggestion for an unknown identifier."""
    matches = difflib.get_close_matches(unknown, list(candidates), n=1, cutoff=cutoff)
    return matches[0] if matches else None


def format_diagnostic(source: str, diag: Diagnostic, filename: str = "<stdin>") -> str:
    """Render a Rust-style diagnostic with error code, line/col, caret underline, and hint."""
    lines = source.splitlines()
    src_line = lines[diag.line - 1] if 1 <= diag.line <= len(lines) else ""
    gutter_w = len(str(diag.line))
    pad = " " * gutter_w
    col = max(1, diag.column)
    caret_len = max(1, diag.length)
    caret_line = " " * (col - 1) + "^" * caret_len

    out = [
        f"{diag.severity}[{diag.code}]: {diag.message}",
        f"{pad} --> {filename}:{diag.line}:{col}",
        f"{pad} |",
        f"{diag.line} | {src_line}",
        f"{pad} | {caret_line}",
    ]
    if diag.hint:
        out.append(f"{pad} = help: {diag.hint}")
    return "\n".join(out)
