"""Pratt expression parser for Whisper (.wh): arithmetic, logic, ??, and pipe |>."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LiteralExpr:
    value: Any


@dataclass(frozen=True)
class IdentExpr:
    name: str


@dataclass(frozen=True)
class UnaryExpr:
    op: str
    operand: Any


@dataclass(frozen=True)
class BinaryExpr:
    op: str
    left: Any
    right: Any


_PRECEDENCE: dict[str, tuple[int, bool]] = {
    "|>": (1, False),
    "??": (2, True),
    "or": (3, False),
    "and": (4, False),
    "==": (5, False),
    "!=": (5, False),
    "<": (5, False),
    "<=": (5, False),
    ">": (5, False),
    ">=": (5, False),
    "+": (6, False),
    "-": (6, False),
    "*": (7, False),
    "/": (7, False),
    "%": (7, False),
    "**": (8, True),
}


def tokenize_expr(src: str) -> list[str]:
    """Minimal expression tokenizer for standalone Pratt parsing."""
    tokens: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if i + 1 < n and src[i : i + 2] in ("|>", "??", "==", "!=", "<=", ">=", "**"):
            tokens.append(src[i : i + 2])
            i += 2
            continue
        if ch in "+-*/%()<>!":
            tokens.append(ch)
            i += 1
            continue
        if ch.isdigit():
            j = i
            while j < n and (src[j].isdigit() or src[j] == "."):
                j += 1
            tokens.append(src[i:j])
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            tokens.append(src[i:j])
            i = j
            continue
        raise SyntaxError(f"Unexpected character in expression: {ch!r}")
    return tokens


class ExprParser:
    """Pratt expression parser with exact Whisper operator precedence."""

    def __init__(self, tokens: list[str]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def advance(self) -> str:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self, min_bp: int = 0) -> Any:
        tok = self.advance()
        if tok == "(":
            lhs = self.parse(0)
            if self.advance() != ")":
                raise SyntaxError("Expected ')'")
        elif tok in ("-", "not", "!"):
            rhs = self.parse(9)
            lhs = UnaryExpr(tok, rhs)
        elif tok.replace(".", "", 1).isdigit():
            lhs = LiteralExpr(float(tok) if "." in tok else int(tok))
        elif tok in ("true", "false"):
            lhs = LiteralExpr(tok == "true")
        else:
            lhs = IdentExpr(tok)

        while (op := self.peek()) is not None and op in _PRECEDENCE:
            bp, right_assoc = _PRECEDENCE[op]
            if bp < min_bp:
                break
            self.advance()
            next_min = bp if right_assoc else bp + 1
            rhs = self.parse(next_min)
            lhs = BinaryExpr(op, lhs, rhs)
        return lhs


def parse_expr(src: str) -> Any:
    """Parse a Whisper expression string into an AST node."""
    return ExprParser(tokenize_expr(src)).parse(0)


def main() -> int:
    ast1 = parse_expr("1 + 2 * 3")
    assert isinstance(ast1, BinaryExpr) and ast1.op == "+"
    assert isinstance(ast1.right, BinaryExpr) and ast1.right.op == "*"

    ast2 = parse_expr("x |> f |> g")
    assert isinstance(ast2, BinaryExpr) and ast2.op == "|>"
    assert isinstance(ast2.left, BinaryExpr) and ast2.left.op == "|>"

    ast3 = parse_expr("a ?? b + 1")
    assert isinstance(ast3, BinaryExpr) and ast3.op == "??"
    assert isinstance(ast3.right, BinaryExpr) and ast3.right.op == "+"

    print("WHISP_012_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
