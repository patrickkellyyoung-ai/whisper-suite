"""WHISP-010: Lexer error recovery & regression suite."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class LexDiagnostic:
    line: int
    col: int
    message: str


@dataclass(frozen=True)
class LexToken:
    kind: str
    lexeme: str
    line: int
    col: int


def lex_with_recovery(source: str) -> tuple[List[LexToken], List[LexDiagnostic]]:
    """Lex Whisper source, recovering after invalid tokens to collect all diagnostics."""
    tokens: List[LexToken] = []
    diags: List[LexDiagnostic] = []

    for line_no, line in enumerate(source.splitlines(), start=1):
        i = 0
        n = len(line)
        while i < n:
            ch = line[i]
            if ch in (" ", "\t"):
                i += 1
                continue
            if ch == "#":
                break
            if ch == '"':
                start = i
                i += 1
                while i < n and line[i] != '"':
                    i += 1
                if i >= n:
                    diags.append(LexDiagnostic(line_no, start + 1, "Unterminated string literal"))
                else:
                    i += 1
                    tokens.append(LexToken("STRING", line[start:i], line_no, start + 1))
                continue
            if ch.isalpha() or ch == "_":
                start = i
                while i < n and (line[i].isalnum() or line[i] == "_"):
                    i += 1
                tokens.append(LexToken("IDENT", line[start:i], line_no, start + 1))
                continue
            if ch.isdigit():
                start = i
                while i < n and line[i].isdigit():
                    i += 1
                tokens.append(LexToken("INT", line[start:i], line_no, start + 1))
                continue
            if ch in ("=", "+", "-", "*", "/"):
                tokens.append(LexToken("OP", ch, line_no, i + 1))
                i += 1
                continue

            # Invalid character: record diagnostic and advance 1 char to recover
            diags.append(LexDiagnostic(line_no, i + 1, f"Unexpected character {ch!r}"))
            i += 1

    return tokens, diags


def test_lexer_collects_multiple_independent_errors() -> None:
    src = (
        "let x = 1 @ 2\n"
        'let s = "unterminated\n'
        "let y = $ + 3\n"
    )
    tokens, diags = lex_with_recovery(src)
    assert len(diags) == 3, f"Expected 3 diagnostics, got {diags}"
    assert diags[0].line == 1 and "@" in diags[0].message
    assert diags[1].line == 2 and "Unterminated" in diags[1].message
    assert diags[2].line == 3 and "$" in diags[2].message
    assert any(t.lexeme == "y" for t in tokens)
    assert any(t.lexeme == "3" for t in tokens)


if __name__ == "__main__":
    test_lexer_collects_multiple_independent_errors()
    print("WHISP-010 PASS: Lexer error recovery collected 3 distinct lexical diagnostics in one pass.")
