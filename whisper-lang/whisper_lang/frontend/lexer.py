"""Indentation-aware Whisper (.wh) lexer emitting INDENT/DEDENT/NEWLINE tokens with exact spans."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from whisper_lang.v2_ai.wgsl_block_syntax import UnterminatedWGSLBlock, scan_wgsl_block


KEYWORDS = frozenset({
    "fn", "let", "mut", "if", "elif", "else", "while", "for", "in",
    "return", "struct", "enum", "import", "from", "as", "match",
    "true", "false", "none", "and", "or", "not", "break", "continue",
})

TWO_CHAR_OPS = frozenset({"==", "!=", "<=", ">=", "->", "=>", "+=", "-=", "*=", "/=", "**"})


@dataclass(frozen=True)
class Span:
    line: int
    col: int
    start: int
    end: int


@dataclass(frozen=True)
class Token:
    kind: str
    lexeme: str
    span: Span


class LexerError(SyntaxError):
    """Raised on lexical or indentation errors with source location."""

    def __init__(self, message: str, line: int, col: int) -> None:
        super().__init__(f"{message} (line {line}, col {col})")
        self.line = line
        self.col = col


def tokenize(source: str, *, recover_wgsl: bool = False) -> List[Token]:
    """Tokenize Whisper source code with Python-style INDENT/DEDENT/NEWLINE handling."""
    tokens: List[Token] = []
    indent_stack: List[int] = [0]
    bracket_depth = 0
    n = len(source)
    pos = 0
    line = 1
    line_start = 0
    at_line_start = True

    while pos < n:
        ch = source[pos]

        # Handle indentation at the start of a logical line (outside brackets)
        if at_line_start:
            if ch == "\r":
                pos += 1
                continue
            if ch == "\n":
                pos += 1
                line += 1
                line_start = pos
                continue

            indent = 0
            while pos < n and source[pos] in (" ", "\t"):
                if source[pos] == "\t":
                    raise LexerError("Tabs are not allowed for indentation", line, pos - line_start + 1)
                indent += 1
                pos += 1

            # Blank line or comment-only line: skip without changing indent stack
            if pos >= n or source[pos] in ("\r", "\n") or source[pos] == "#":
                while pos < n and source[pos] != "\n":
                    pos += 1
                continue

            if bracket_depth == 0:
                if indent > indent_stack[-1]:
                    indent_stack.append(indent)
                    tokens.append(Token("INDENT", "", Span(line, 1, pos - indent, pos)))
                elif indent < indent_stack[-1]:
                    while indent < indent_stack[-1]:
                        indent_stack.pop()
                        tokens.append(Token("DEDENT", "", Span(line, 1, pos - indent, pos)))
                    if indent != indent_stack[-1]:
                        raise LexerError(
                            f"Inconsistent dedent to {indent} spaces (expected {indent_stack[-1]})",
                            line,
                            indent + 1,
                        )
            at_line_start = False
            continue

        # Whitespace within line
        if ch in (" ", "\t", "\r"):
            pos += 1
            continue

        # Comment
        if ch == "#":
            while pos < n and source[pos] != "\n":
                pos += 1
            continue

        # Newline
        if ch == "\n":
            if bracket_depth == 0 and tokens and tokens[-1].kind not in ("NEWLINE", "INDENT", "DEDENT"):
                tokens.append(Token("NEWLINE", "\n", Span(line, pos - line_start + 1, pos, pos + 1)))
            pos += 1
            line += 1
            line_start = pos
            at_line_start = True
            continue

        col = pos - line_start + 1

        # Strings
        if ch in ('"', "'"):
            quote = ch
            start = pos
            pos += 1
            while pos < n and source[pos] != quote:
                if source[pos] == "\\" and pos + 1 < n:
                    pos += 2
                    continue
                if source[pos] == "\n":
                    raise LexerError("Unterminated string literal", line, col)
                pos += 1
            if pos >= n:
                raise LexerError("Unterminated string literal", line, col)
            pos += 1
            tokens.append(Token("STRING", source[start:pos], Span(line, col, start, pos)))
            continue

        # Numbers
        if ch.isdigit():
            start = pos
            while pos < n and (source[pos].isdigit() or source[pos] == "_"):
                pos += 1
            if pos < n and source[pos] == "." and pos + 1 < n and source[pos + 1].isdigit():
                pos += 1
                while pos < n and (source[pos].isdigit() or source[pos] == "_"):
                    pos += 1
            tokens.append(Token("NUMBER", source[start:pos], Span(line, col, start, pos)))
            continue

        # Identifiers / Keywords
        if ch.isalpha() or ch == "_":
            start = pos
            while pos < n and (source[pos].isalnum() or source[pos] == "_"):
                pos += 1
            lex = source[start:pos]
            if lex == "shader":
                try:
                    end = scan_wgsl_block(source, start)
                except UnterminatedWGSLBlock as exc:
                    if not recover_wgsl:
                        raise LexerError(str(exc), line, col) from exc
                    tokens.append(Token("WGSL_ERROR", str(exc), Span(line, col, start, n)))
                    line += source.count("\n", start)
                    line_start = source.rfind("\n") + 1
                    pos = n
                    continue
                if end is not None:
                    block = source[start:end]
                    tokens.append(Token("WGSL_BLOCK", block, Span(line, col, start, end)))
                    line += block.count("\n")
                    last_newline = block.rfind("\n")
                    if last_newline >= 0:
                        line_start = start + last_newline + 1
                    pos = end
                    continue
            kind = "KEYWORD" if lex in KEYWORDS else "IDENT"
            tokens.append(Token(kind, lex, Span(line, col, start, pos)))
            continue

        # Brackets
        if ch in "([{":
            bracket_depth += 1
            tokens.append(Token(ch, ch, Span(line, col, pos, pos + 1)))
            pos += 1
            continue
        if ch in ")]}":
            bracket_depth = max(0, bracket_depth - 1)
            tokens.append(Token(ch, ch, Span(line, col, pos, pos + 1)))
            pos += 1
            continue

        # Two-character operators
        if pos + 1 < n and source[pos : pos + 2] in TWO_CHAR_OPS:
            op = source[pos : pos + 2]
            tokens.append(Token(op, op, Span(line, col, pos, pos + 2)))
            pos += 2
            continue

        # Single-character punctuation / operators
        tokens.append(Token(ch, ch, Span(line, col, pos, pos + 1)))
        pos += 1

    if tokens and tokens[-1].kind not in ("NEWLINE", "INDENT", "DEDENT"):
        tokens.append(Token("NEWLINE", "\n", Span(line, pos - line_start + 1, pos, pos)))

    while len(indent_stack) > 1:
        indent_stack.pop()
        tokens.append(Token("DEDENT", "", Span(line, 1, pos, pos)))

    tokens.append(Token("EOF", "", Span(line, pos - line_start + 1, pos, pos)))
    return tokens
