"""Control-flow parser for Whisper (.wh): if/elif/else, for, while, break, continue."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple, Union

from whisper_lang.frontend.lexer import Token, tokenize


@dataclass(frozen=True)
class BreakStmt:
    pass


@dataclass(frozen=True)
class ContinueStmt:
    pass


@dataclass(frozen=True)
class ReturnStmt:
    expr: str


@dataclass(frozen=True)
class SimpleStmt:
    text: str


@dataclass(frozen=True)
class WhileStmt:
    cond: str
    body: List["Stmt"] = field(default_factory=list)


@dataclass(frozen=True)
class ForStmt:
    var: str
    iter_expr: str
    body: List["Stmt"] = field(default_factory=list)


@dataclass(frozen=True)
class IfStmt:
    branches: List[Tuple[str, List["Stmt"]]] = field(default_factory=list)
    else_body: List["Stmt"] = field(default_factory=list)


Stmt = Union[IfStmt, WhileStmt, ForStmt, BreakStmt, ContinueStmt, ReturnStmt, SimpleStmt]


class ControlParseError(SyntaxError):
    pass


class _Parser:
    def __init__(self, tokens: List[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> Token:
        return self.tokens[self.pos]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def _consume_until_colon_or_newline(self, stop_at_colon: bool = False) -> str:
        parts: List[str] = []
        while self.peek().kind not in ("NEWLINE", "EOF", "DEDENT"):
            if stop_at_colon and self.peek().kind == ":":
                self.advance()
                break
            parts.append(self.advance().lexeme)
        if self.peek().kind == "NEWLINE":
            self.advance()
        return " ".join(p for p in parts if p)

    def _parse_suite(self) -> List[Stmt]:
        if self.peek().kind != "INDENT":
            raise ControlParseError(f"Expected INDENT, got {self.peek().kind}")
        self.advance()
        stmts: List[Stmt] = []
        while self.peek().kind not in ("DEDENT", "EOF"):
            if self.peek().kind == "NEWLINE":
                self.advance()
                continue
            stmts.append(self.parse_stmt())
        if self.peek().kind == "DEDENT":
            self.advance()
        return stmts

    def parse_stmt(self) -> Stmt:
        tok = self.peek()
        if tok.kind == "KEYWORD" and tok.lexeme == "if":
            return self._parse_if()
        if tok.kind == "KEYWORD" and tok.lexeme == "while":
            self.advance()
            cond = self._consume_until_colon_or_newline(stop_at_colon=True)
            return WhileStmt(cond=cond, body=self._parse_suite())
        if tok.kind == "KEYWORD" and tok.lexeme == "for":
            self.advance()
            var_tok = self.advance()
            if self.peek().kind == "KEYWORD" and self.peek().lexeme == "in":
                self.advance()
            iter_expr = self._consume_until_colon_or_newline(stop_at_colon=True)
            return ForStmt(var=var_tok.lexeme, iter_expr=iter_expr, body=self._parse_suite())
        if tok.kind == "KEYWORD" and tok.lexeme == "break":
            self._consume_until_colon_or_newline()
            return BreakStmt()
        if tok.kind == "KEYWORD" and tok.lexeme == "continue":
            self._consume_until_colon_or_newline()
            return ContinueStmt()
        if tok.kind == "KEYWORD" and tok.lexeme == "return":
            self.advance()
            expr = self._consume_until_colon_or_newline()
            return ReturnStmt(expr=expr)

        text = self._consume_until_colon_or_newline()
        return SimpleStmt(text=text)

    def _parse_if(self) -> IfStmt:
        self.advance()  # 'if'
        cond = self._consume_until_colon_or_newline(stop_at_colon=True)
        branches: List[Tuple[str, List[Stmt]]] = [(cond, self._parse_suite())]

        while self.peek().kind == "KEYWORD" and self.peek().lexeme == "elif":
            self.advance()
            e_cond = self._consume_until_colon_or_newline(stop_at_colon=True)
            branches.append((e_cond, self._parse_suite()))

        else_body: List[Stmt] = []
        if self.peek().kind == "KEYWORD" and self.peek().lexeme == "else":
            self.advance()
            self._consume_until_colon_or_newline(stop_at_colon=True)
            else_body = self._parse_suite()

        return IfStmt(branches=branches, else_body=else_body)


def parse_control_flow(source: str) -> List[Stmt]:
    """Parse Whisper source into control-flow AST statements."""
    tokens = tokenize(source)
    parser = _Parser(tokens)
    stmts: List[Stmt] = []
    while parser.peek().kind != "EOF":
        if parser.peek().kind == "NEWLINE":
            parser.advance()
            continue
        stmts.append(parser.parse_stmt())
    return stmts
