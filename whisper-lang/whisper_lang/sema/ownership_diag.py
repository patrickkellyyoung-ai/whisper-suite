"""Ownership & borrow multi-span diagnostic renderer for Whisper (.wh)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class SourceSpan:
    file: str
    line: int
    col: int
    length: int = 1


@dataclass(frozen=True)
class OwnershipDiagnostic:
    code: str
    message: str
    primary_span: SourceSpan
    secondary_span: SourceSpan
    primary_label: str = "conflicting use here"
    secondary_label: str = "value moved/borrowed here"


def _format_span_line(span: SourceSpan, label: str, marker: str, source_lines: Sequence[str]) -> str:
    idx = span.line - 1
    src_line = source_lines[idx] if 0 <= idx < len(source_lines) else ""
    pad = " " * max(0, span.col - 1)
    underline = marker * max(1, span.length)
    return (
        f"  --> {span.file}:{span.line}:{span.col}\n"
        f"   |\n"
        f"{span.line:3d}| {src_line}\n"
        f"   | {pad}{underline} {label}"
    )


def render_ownership_diagnostic(
    diag: OwnershipDiagnostic,
    source_lines: Sequence[str],
) -> str:
    """Render a multi-span ownership/borrow diagnostic with original and conflicting sites."""
    header = f"error[{diag.code}]: {diag.message}"
    sec = _format_span_line(diag.secondary_span, diag.secondary_label, "-", source_lines)
    pri = _format_span_line(diag.primary_span, diag.primary_label, "^", source_lines)
    return f"{header}\n{sec}\n{pri}"
