"""WHISP-047: Rich Rust-style source diagnostic renderer.

Compilers earn trust at the error site. This module renders one
:class:`Diagnostic` against its source text the way rustc does - severity
and code header, ``--> file:line:col`` locator, the offending line(s) with
``^^^`` carets under the exact span, and an optional ``= help:`` hint line.
Caret alignment is exact by construction: the gutter width derives from
the largest line number shown, tabs expand (tabsize 4) identically in the
source line and in the caret prefix, and a span crossing lines renders
carets on every covered line, partial at both ends.

Colour is opt-in (``color=True`` wraps severity and carets in ANSI codes);
plain rendering - the default, and what tests and pipes consume - contains
no escape sequences at all.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SEVERITY_ERROR = "error"
SEVERITY_WARNING = "warning"
SEVERITY_NOTE = "note"
SEVERITY_HELP = "help"
SEVERITIES = (SEVERITY_ERROR, SEVERITY_WARNING, SEVERITY_NOTE, SEVERITY_HELP)

_ANSI = {
    SEVERITY_ERROR: "\x1b[1;31m",
    SEVERITY_WARNING: "\x1b[1;33m",
    SEVERITY_NOTE: "\x1b[1;36m",
    SEVERITY_HELP: "\x1b[1;32m",
}
_RESET = "\x1b[0m"
TAB_SIZE = 4


@dataclass(frozen=True)
class Diagnostic:
    """One compiler diagnostic anchored to a source span."""

    code: str
    message: str
    severity: str = SEVERITY_ERROR
    line: int = 1  # 1-based start line
    col: int = 1  # 1-based start column (character index into the line)
    length: int = 1  # span length in characters (may cross lines)
    end_line: Optional[int] = None  # derived from length when None
    hint: Optional[str] = None
    file: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.code:
            raise ValueError("diagnostic code must be non-empty")
        if not self.message:
            raise ValueError("diagnostic message must be non-empty")
        if self.severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}, got {self.severity!r}")
        if self.line < 1 or self.col < 1 or self.length < 1:
            raise ValueError("line, col and length must all be >= 1")
        if self.end_line is not None and self.end_line < self.line:
            raise ValueError("end_line cannot precede line")


def _expand_tabs(text: str) -> str:
    return text.expandtabs(TAB_SIZE)


def _caret_prefix(source_line: str, col: int) -> int:
    """Display width of source_line[:col-1] with tabs expanded."""
    return len(_expand_tabs(source_line[: max(0, col - 1)]))


def _span_lines(diagnostic: Diagnostic, source_lines: List[str]) -> List[Tuple[int, int, int]]:
    """(line_no, caret_start_display, caret_count) for every covered line."""
    start_line = diagnostic.line
    if diagnostic.end_line is not None:
        end_line = diagnostic.end_line
    else:
        # Walk forward consuming length characters (excluding newlines,
        # which splitlines already removed).
        remaining = diagnostic.length
        end_line = start_line
        idx = start_line - 1
        while remaining > 0 and idx < len(source_lines):
            available = len(source_lines[idx]) - (diagnostic.col - 1 if idx == start_line - 1 else 0)
            if remaining <= available:
                break
            remaining -= max(available, 0)
            end_line += 1
            idx += 1
            if idx >= len(source_lines):
                break

    spanned = []
    for line_no in range(start_line, end_line + 1):
        if not (1 <= line_no <= len(source_lines)):
            continue
        raw = source_lines[line_no - 1]
        if line_no == start_line and line_no == end_line:
            first = diagnostic.col
            last = diagnostic.col + diagnostic.length - 1
        elif line_no == start_line:
            first = diagnostic.col
            last = len(raw)
        elif line_no == end_line:
            first = 1
            if diagnostic.end_line is not None:
                last = len(raw.rstrip("\n"))
                # With an explicit end_line, underline to the given col end:
                # length still governs the final line.
                last = min(len(raw), max(1, diagnostic.col + diagnostic.length - 1)) if line_no == start_line else len(raw)
                # Multi-line explicit spans underline through end_line's col:
                # recompute remaining length walked from the start.
                last = _end_col_on_last_line(diagnostic, source_lines, end_line)
            else:
                last = _end_col_on_last_line(diagnostic, source_lines, end_line)
        else:
            first, last = 1, len(raw)
        caret_start = _caret_prefix(raw, first)
        caret_count = max(1, _caret_prefix(raw, last + 1) - caret_start)
        spanned.append((line_no, caret_start, caret_count))
    return spanned


def _end_col_on_last_line(diagnostic: Diagnostic, source_lines: List[str], end_line: int) -> int:
    """1-based column (inclusive) where the span ends on its final line."""
    remaining = diagnostic.length
    for line_no in range(diagnostic.line, end_line + 1):
        raw = source_lines[line_no - 1] if line_no - 1 < len(source_lines) else ""
        start_col = diagnostic.col if line_no == diagnostic.line else 1
        available = len(raw) - (start_col - 1)
        if line_no == end_line:
            return start_col + max(remaining, 1) - 1
        remaining -= max(available, 0)
    return 1


def render(
    diagnostic: Diagnostic,
    source_text: str,
    *,
    color: bool = False,
    filename: Optional[str] = None,
) -> str:
    """Render one diagnostic against ``source_text`` (rustc style)."""
    source_lines = source_text.splitlines()
    display_file = filename or diagnostic.file or "<input>"
    spanned = _span_lines(diagnostic, source_lines)
    if not spanned:
        spanned = [(diagnostic.line, diagnostic.col - 1, diagnostic.length)]

    gutter = max(len(str(line_no)) for line_no, _, _ in spanned)
    pad = " " * gutter

    severity = diagnostic.severity
    header_word = severity
    code_part = f"[{diagnostic.code}]"
    if color:
        header_word = f"{_ANSI[severity]}{severity}{code_part}{_RESET}"
        code_part = ""
    lines = [
        f"{header_word}{code_part}: {diagnostic.message}",
        f"{pad}--> {display_file}:{diagnostic.line}:{diagnostic.col}",
        f"{pad} |",
    ]
    for line_no, caret_start, caret_count in spanned:
        raw = source_lines[line_no - 1] if 1 <= line_no <= len(source_lines) else ""
        carets = "^" * caret_count
        if color:
            carets = f"{_ANSI[severity]}{carets}{_RESET}"
        lines.append(f"{line_no:>{gutter}} | {_expand_tabs(raw)}")
        lines.append(f"{pad} | {' ' * caret_start}{carets}")
    if diagnostic.hint:
        lines.append(f"{pad} = help: {diagnostic.hint}")
    return "\n".join(lines)


def render_all(
    diagnostics: Sequence[Diagnostic],
    source_text: str,
    *,
    color: bool = False,
    filename: Optional[str] = None,
) -> str:
    """Render many diagnostics sorted by (line, col, code), blank-line joined."""
    ordered = sorted(diagnostics, key=lambda d: (d.line, d.col, d.code))
    return "\n\n".join(render(d, source_text, color=color, filename=filename) for d in ordered)


@dataclass
class DiagnosticBag:
    """Collector with rustc-style exit semantics."""

    diagnostics: List[Diagnostic] = field(default_factory=list)

    def add(self, diagnostic: Diagnostic) -> None:
        self.diagnostics.append(diagnostic)

    def error(self, code: str, message: str, **kwargs) -> Diagnostic:
        diag = Diagnostic(code=code, message=message, severity=SEVERITY_ERROR, **kwargs)
        self.add(diag)
        return diag

    def warning(self, code: str, message: str, **kwargs) -> Diagnostic:
        diag = Diagnostic(code=code, message=message, severity=SEVERITY_WARNING, **kwargs)
        self.add(diag)
        return diag

    @property
    def has_errors(self) -> bool:
        return any(d.severity == SEVERITY_ERROR for d in self.diagnostics)

    def exit_code(self) -> int:
        return 1 if self.has_errors else 0

    def render_all(self, source_text: str, *, color: bool = False, filename: Optional[str] = None) -> str:
        return render_all(self.diagnostics, source_text, color=color, filename=filename)


def main(argv: Optional[Sequence[str]] = None) -> int:
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    source = "let total = 0;\nlet y = x + 1;\nprint(y);\n"
    diag = Diagnostic(
        code="WHISP-E001", message="undefined variable `x`",
        line=2, col=9, length=1, hint="declare it first: let x = ...",
    )
    rendered = render(diag, source, filename="main.wh")
    expected = (
        "error[WHISP-E001]: undefined variable `x`\n"
        " --> main.wh:2:9\n"
        "  |\n"
        "2 | let y = x + 1;\n"
        "  |         ^\n"
        "  = help: declare it first: let x = ..."
    )
    check("single-line render matches rustc shape exactly", rendered == expected)
    check("plain render has no ANSI escapes", "\x1b[" not in rendered)

    multi = Diagnostic(code="WHISP-E002", message="span crosses lines", line=1, col=5, length=20)
    multi_rendered = render(multi, source, filename="main.wh")
    caret_lines = [line for line in multi_rendered.splitlines() if "^" in line]
    check("multi-line span carets appear on covered lines", len(caret_lines) >= 2)

    colored = render(diag, source, color=True, filename="main.wh")
    check("color render carries ANSI codes", "\x1b[" in colored)

    bag = DiagnosticBag()
    bag.warning("WHISP-W010", "unused variable", line=1, col=5, length=5)
    check("warning-only bag exits 0", bag.exit_code() == 0)
    bag.error("WHISP-E001", "boom", line=2, col=9)
    check("bag with an error exits 1", bag.exit_code() == 1)

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"WHISP047_DIAGNOSTICS_FAIL {failed}/{len(checks)}")
        return 1
    print(rendered)
    print(f"WHISP047_DIAGNOSTICS_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
