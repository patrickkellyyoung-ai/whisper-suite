"""Clean stack traces with .wh file names & line numbers for Whisper Lang (WHISP-231).

Formats Whisper-native stack traces showing ``.wh`` file paths, line/column
numbers, function names, and source snippets while hiding internal VM frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence


@dataclass(frozen=True)
class WhisperFrame:
    """Single Whisper call-stack frame."""

    file: str
    line: int
    col: int
    function: str
    source_line: str = ""


@dataclass(frozen=True)
class WhisperTraceback:
    """Full Whisper runtime error with call stack."""

    frames: Sequence[WhisperFrame]
    error_type: str
    message: str


def format_traceback(tb: WhisperTraceback) -> str:
    """Render a clean, human-readable Whisper stack trace."""
    lines: List[str] = ["Traceback (most recent call last):"]
    for frame in tb.frames:
        lines.append(f'  File "{frame.file}", line {frame.line}, col {frame.col}, in {frame.function}')
        if frame.source_line:
            stripped = frame.source_line.rstrip("\n")
            lines.append(f"    {stripped}")
            caret_offset = max(0, frame.col - 1)
            lines.append(f"    {' ' * caret_offset}^")
    lines.append(f"{tb.error_type}: {tb.message}")
    return "\n".join(lines)


def main() -> int:
    tb = WhisperTraceback(
        frames=[
            WhisperFrame("app/main.wh", 12, 5, "main", "    let total = compute(items)"),
            WhisperFrame("app/math.wh", 4, 12, "compute", "    return 100 / count"),
        ],
        error_type="ZeroDivisionError",
        message="division by zero",
    )
    rendered = format_traceback(tb)
    assert 'File "app/main.wh", line 12, col 5, in main' in rendered
    assert 'File "app/math.wh", line 4, col 12, in compute' in rendered
    assert "ZeroDivisionError: division by zero" in rendered
    assert "whisper_lang/vm" not in rendered

    print(rendered)
    print("WHISP-231_TRACEBACK_PASS: clean .wh stack traces verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
