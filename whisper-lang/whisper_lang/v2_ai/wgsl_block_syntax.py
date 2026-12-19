"""Scan embedded WGSL blocks without interpreting their contents as Whisper."""
from __future__ import annotations

import re
import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

_HEADER = re.compile(r"shader[ \t]+wgsl[ \t]*\{")
_DELIMITER = re.compile(r"//|/\*|\*/|[{}\n]")


class UnterminatedWGSLBlock(SyntaxError):
    """The embedded block or one of its comments never closed."""


def scan_wgsl_block(source: str, offset: int) -> int | None:
    """Return the index after the outer brace, or None for an unrelated identifier."""
    header = _HEADER.match(source, offset)
    if header is None:
        return None
    brace_depth = 1
    comment_depth = 0
    line_comment = False
    for token in _DELIMITER.finditer(source, header.end()):
        delimiter = token.group()
        if line_comment:
            line_comment = delimiter != "\n"
        elif comment_depth:
            if delimiter == "/*":
                comment_depth += 1
            elif delimiter == "*/":
                comment_depth -= 1
        elif delimiter == "//":
            line_comment = True
        elif delimiter == "/*":
            comment_depth = 1
        elif delimiter == "{":
            brace_depth += 1
        elif delimiter == "}":
            brace_depth -= 1
            if brace_depth == 0:
                return token.end()
    if comment_depth:
        raise UnterminatedWGSLBlock("Unterminated block comment in WGSL shader")
    raise UnterminatedWGSLBlock("Unterminated WGSL shader block")


def wgsl_body(block: str) -> str:
    """Extract the verbatim body from a block already validated by the scanner."""
    header = _HEADER.match(block)
    if header is None or not block.endswith("}"):
        raise ValueError("Expected a complete shader wgsl block")
    return block[header.end():-1]


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_004_wgsl_syntax.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-004-R2 WGSL SYNTAX PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
