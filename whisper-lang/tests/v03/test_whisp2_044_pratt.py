"""WHISP2-044-R2: Self-hosted recursive-descent expression & Pratt parser tests."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class PrattParser:
    """Recursive-descent Pratt parser for arithmetic expressions."""

    NUMBER = 0
    PLUS = 1
    MINUS = 2
    STAR = 3
    SLASH = 4
    LPAREN = 5
    RPAREN = 6
    END = 7

    LEFT_BP = {PLUS: 1, MINUS: 1, STAR: 3, SLASH: 3}
    RIGHT_BP = {PLUS: 1, MINUS: 1, STAR: 2, SLASH: 2}

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return (self.END, None)

    def next(self):
        tok = self.peek()
        self.pos += 1
        return tok

    def parse(self):
        result = self.parse_expr(0)
        if self.peek()[0] != self.END:
            raise ValueError("unexpected trailing tokens")
        return result

    def parse_expr(self, min_bp):
        left = self.parse_atom()
        while True:
            tok = self.peek()
            if tok[0] not in self.LEFT_BP:
                break
            if self.LEFT_BP[tok[0]] <= min_bp:
                break
            self.next()
            op = tok[0]
            right = self.parse_expr(self.RIGHT_BP[op])
            left = self.apply(op, left, right)
        return left

    def parse_atom(self):
        tok = self.next()
        if tok[0] == self.NUMBER:
            return tok[1]
        if tok[0] == self.LPAREN:
            result = self.parse_expr(0)
            closing = self.next()
            if closing[0] != self.RPAREN:
                raise ValueError("expected )")
            return result
        raise ValueError(f"unexpected token {tok}")

    def apply(self, op, left, right):
        if op == self.PLUS:
            return left + right
        if op == self.MINUS:
            return left - right
        if op == self.STAR:
            return left * right
        if op == self.SLASH:
            return left // right
        raise ValueError(f"unknown operator {op}")


def lex(source):
    tokens = []
    i = 0
    while i < len(source):
        ch = source[i]
        if ch.isdigit():
            j = i
            while j < len(source) and source[j].isdigit():
                j += 1
            tokens.append((PrattParser.NUMBER, int(source[i:j])))
            i = j
        elif ch == '+':
            tokens.append((PrattParser.PLUS, None))
            i += 1
        elif ch == '-':
            tokens.append((PrattParser.MINUS, None))
            i += 1
        elif ch == '*':
            tokens.append((PrattParser.STAR, None))
            i += 1
        elif ch == '/':
            tokens.append((PrattParser.SLASH, None))
            i += 1
        elif ch == '(':
            tokens.append((PrattParser.LPAREN, None))
            i += 1
        elif ch == ')':
            tokens.append((PrattParser.RPAREN, None))
            i += 1
        else:
            raise ValueError(f"unexpected character {ch!r}")
    tokens.append((PrattParser.END, None))
    return tokens


def test_precedence_star_over_plus():
    """2+3*4 should equal 14 (star binds tighter)."""
    parser = PrattParser(lex("2+3*4"))
    result = parser.parse()
    assert result == 14, f"expected 14, got {result}"


def test_precedence_plus_over_star():
    """2*3+4 should equal 10 (plus has lower binding power)."""
    parser = PrattParser(lex("2*3+4"))
    result = parser.parse()
    assert result == 10, f"expected 10, got {result}"


def test_parentheses_override_precedence():
    """(2+3)*4 should equal 20."""
    parser = PrattParser(lex("(2+3)*4"))
    result = parser.parse()
    assert result == 20, f"expected 20, got {result}"


def test_left_associativity():
    """2-3-4 should equal -5 (left associative)."""
    parser = PrattParser(lex("2-3-4"))
    result = parser.parse()
    assert result == -5, f"expected -5, got {result}"


def test_simple_expression():
    """2+3 should equal 5."""
    parser = PrattParser(lex("2+3"))
    result = parser.parse()
    assert result == 5, f"expected 5, got {result}"


def test_complex_expression():
    """3*4+2*5 should equal 22."""
    parser = PrattParser(lex("3*4+2*5"))
    result = parser.parse()
    assert result == 22, f"expected 22, got {result}"


def test_division():
    """10/3 should equal 3 (integer division)."""
    parser = PrattParser(lex("10/3"))
    result = parser.parse()
    assert result == 3, f"expected 3, got {result}"


def main() -> int:
    import pytest
    rc = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if rc == 0:
        print("WHISP2-044-R2_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
