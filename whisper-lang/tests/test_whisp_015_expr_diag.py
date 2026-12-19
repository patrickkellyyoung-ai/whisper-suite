"""Expression parser error recovery & diagnostics for Whisper Lang (WHISP-015).

Reports missing operands, unclosed delimiters, and expected-token hints with
exact source spans, while recovering cleanly to parse subsequent expressions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class Span:
    line: int
    col: int
    length: int


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str
    hint: str
    span: Span


@dataclass(frozen=True)
class Token:
    kind: str  # INT, IDENT, OP, LPAREN, RPAREN, LBRACK, RBRACK, COMMA, EOF
    lexeme: str
    span: Span


def tokenize_expr(src: str) -> List[Token]:
    tokens: List[Token] = []
    i = 0
    line = 1
    col = 1
    n = len(src)
    while i < n:
        ch = src[i]
        if ch in (" ", "\t", "\r"):
            i += 1
            col += 1
            continue
        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue
        if ch.isdigit():
            start = i
            start_col = col
            while i < n and src[i].isdigit():
                i += 1
                col += 1
            tokens.append(Token("INT", src[start:i], Span(line, start_col, i - start)))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            start_col = col
            while i < n and (src[i].isalnum() or src[i] == "_"):
                i += 1
                col += 1
            tokens.append(Token("IDENT", src[start:i], Span(line, start_col, i - start)))
            continue
        if src.startswith("|>", i) or src.startswith("?.", i):
            tokens.append(Token("OP", src[i : i + 2], Span(line, col, 2)))
            i += 2
            col += 2
            continue
        if ch in "+-*/":
            tokens.append(Token("OP", ch, Span(line, col, 1)))
            i += 1
            col += 1
            continue
        single = {"(": "LPAREN", ")": "RPAREN", "[": "LBRACK", "]": "RBRACK", ",": "COMMA"}
        if ch in single:
            tokens.append(Token(single[ch], ch, Span(line, col, 1)))
            i += 1
            col += 1
            continue
        i += 1
        col += 1
    tokens.append(Token("EOF", "", Span(line, col, 0)))
    return tokens


class ExprParser:
    """Pratt-style expression parser with diagnostic collection and recovery."""

    def __init__(self, tokens: List[Token]) -> None:
        self.tokens = tokens
        self.pos = 0
        self.diagnostics: List[Diagnostic] = []

    def peek(self) -> Token:
        return self.tokens[min(self.pos, len(self.tokens) - 1)]

    def advance(self) -> Token:
        tok = self.peek()
        if tok.kind != "EOF":
            self.pos += 1
        return tok

    def parse(self) -> Tuple[Optional[object], List[Diagnostic]]:
        node = self._parse_expr(0)
        if self.peek().kind != "EOF":
            tok = self.peek()
            self.diagnostics.append(
                Diagnostic(
                    code="E_UNEXPECTED_TOKEN",
                    message=f"Unexpected token {tok.lexeme!r}",
                    hint="expected operator or end of expression",
                    span=tok.span,
                )
            )
        return node, list(self.diagnostics)

    def _prec(self, op: str) -> int:
        if op == "|>":
            return 1
        if op in ("+", "-"):
            return 2
        if op in ("*", "/"):
            return 3
        if op == "?.":
            return 4
        return 0

    def _parse_expr(self, min_prec: int) -> Optional[object]:
        left = self._parse_prefix()
        while self.peek().kind == "OP":
            op_tok = self.peek()
            prec = self._prec(op_tok.lexeme)
            if prec <= min_prec:
                break
            self.advance()
            right = self._parse_expr(prec)
            if right is None:
                self.diagnostics.append(
                    Diagnostic(
                        code="E_MISSING_OPERAND",
                        message=f"Missing right-hand operand after {op_tok.lexeme!r}",
                        hint=f"expected expression after {op_tok.lexeme!r}",
                        span=op_tok.span,
                    )
                )
                return ("err_binop", op_tok.lexeme, left, None)
            left = ("binop", op_tok.lexeme, left, right)
        return left

    def _parse_prefix(self) -> Optional[object]:
        tok = self.peek()
        if tok.kind in ("INT", "IDENT"):
            self.advance()
            return (tok.kind, tok.lexeme)
        if tok.kind == "LPAREN":
            open_tok = self.advance()
            inner = self._parse_expr(0)
            if self.peek().kind == "RPAREN":
                self.advance()
            else:
                self.diagnostics.append(
                    Diagnostic(
                        code="E_UNCLOSED_PAREN",
                        message="Unclosed '(' delimiter",
                        hint="expected ')' to match '('",
                        span=open_tok.span,
                    )
                )
            return ("group", inner)
        if tok.kind == "LBRACK":
            open_tok = self.advance()
            items: List[object] = []
            if self.peek().kind != "RBRACK" and self.peek().kind != "EOF":
                items.append(self._parse_expr(0))
                while self.peek().kind == "COMMA":
                    self.advance()
                    items.append(self._parse_expr(0))
            if self.peek().kind == "RBRACK":
                self.advance()
            else:
                self.diagnostics.append(
                    Diagnostic(
                        code="E_UNCLOSED_BRACK",
                        message="Unclosed '[' delimiter",
                        hint="expected ']' to match '['",
                        span=open_tok.span,
                    )
                )
            return ("list", items)
        return None


def parse_expression(src: str) -> Tuple[Optional[object], List[Diagnostic]]:
    return ExprParser(tokenize_expr(src)).parse()


def test_positive_expressions() -> None:
    for src in ("1 + 2 * 3", "(a + b) |> f", "x?.y", "[1, 2, 3]"):
        ast, diags = parse_expression(src)
        assert ast is not None, f"Failed to parse {src!r}"
        assert diags == [], f"Unexpected diagnostics for {src!r}: {diags}"


def test_malformed_expression_diagnostics() -> None:
    # 1. Missing operand
    _, d1 = parse_expression("1 + ")
    assert len(d1) == 1 and d1[0].code == "E_MISSING_OPERAND"
    assert d1[0].span == Span(1, 3, 1)

    # 2. Unclosed '('
    _, d2 = parse_expression("(1 + 2")
    assert len(d2) == 1 and d2[0].code == "E_UNCLOSED_PAREN"
    assert d2[0].span == Span(1, 1, 1)
    assert "expected ')'" in d2[0].hint

    # 3. Unclosed '['
    _, d3 = parse_expression("[1, 2")
    assert len(d3) == 1 and d3[0].code == "E_UNCLOSED_BRACK"
    assert d3[0].span == Span(1, 1, 1)

    # 4. Unexpected trailing token
    _, d4 = parse_expression("1 2")
    assert len(d4) == 1 and d4[0].code == "E_UNEXPECTED_TOKEN"
    assert d4[0].span == Span(1, 3, 1)


def main() -> int:
    test_positive_expressions()
    test_malformed_expression_diagnostics()
    print("WHISP-015_EXPR_DIAG_PASS: positive and malformed expression diagnostics verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
