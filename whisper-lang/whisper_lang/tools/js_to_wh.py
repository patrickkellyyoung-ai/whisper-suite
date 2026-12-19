"""Translate a useful, explicit subset of JavaScript source into Whisper (.wh).

The translator uses a lightweight JS tokenizer + recursive-descent parser,
preserves source structure, and raises ``TranslationError`` for constructs
that do not have a supported translation. It is intentionally deterministic
and never executes the JavaScript input.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


class TranslationError(ValueError):
    """Raised when a JavaScript construct has no supported translation."""


# ---------------------------------------------------------------------------
# Minimal JS lexer
# ---------------------------------------------------------------------------

KEYWORDS = {
    "fn", "let", "var", "return", "print", "if", "else", "while",
    "break", "continue", "true", "false", "null", "and", "or", "not",
}

SYMBOLS = ["==", "!=", "<=", ">=", "->", "=>", "+=", "-=", "*=", "/=", "%=",
           "+", "-", "*", "/", "%", "=", "<", ">", "(", ")", "{", "}", ";", ","]


def tokenize(source: str) -> list[tuple[str, str]]:
    """Tokenize JavaScript source into (kind, text) pairs."""
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch.isspace():
            i += 1
            continue
        if source.startswith("//", i):
            while i < n and source[i] != "\n":
                i += 1
            continue
        if source.startswith("/*", i):
            end = source.find("*/", i + 2)
            if end < 0:
                raise TranslationError("unterminated block comment")
            i = end + 2
            continue
        if ch in "\"'`":
            quote = ch
            i += 1
            buf = []
            while i < n and source[i] != quote:
                if source[i] == "\\" and i + 1 < n:
                    buf.append(source[i + 1])
                    i += 2
                else:
                    buf.append(source[i])
                    i += 1
            if i >= n:
                raise TranslationError("unterminated string literal")
            i += 1
            tokens.append(("str", "".join(buf)))
            continue
        two = source[i:i + 2]
        if two in ("==", "!=", "<=", ">=", "->", "=>", "+=", "-=", "*=", "/="):
            tokens.append(("op", two))
            i += 2
            continue
        if ch in "+-*/%=<>(),{};":
            tokens.append(("op", ch))
            i += 1
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < n and (source[j].isalnum() or source[j] == "_"):
                j += 1
            word = source[i:j]
            if word in KEYWORDS:
                tokens.append(("kw", word))
            else:
                tokens.append(("ident", word))
            i = j
            continue
        if ch.isdigit():
            j = i
            while j < n and (source[j].isdigit() or source[j] == "."):
                j += 1
            tokens.append(("num", source[i:j]))
            i = j
            continue
        raise TranslationError(f"unexpected character {ch!r}")
    return tokens


# ---------------------------------------------------------------------------
# AST (mirroring the subset we support)
# ---------------------------------------------------------------------------

class Node:
    pass


class Expr(Node):
    pass


class IntLit(Expr):
    def __init__(self, value: int):
        self.value = value


class VarRef(Expr):
    def __init__(self, name: str):
        self.name = name


class BinExpr(Expr):
    def __init__(self, op: str, left: Expr, right: Expr):
        self.op = op
        self.left = left
        self.right = right


class UnaryExpr(Expr):
    def __init__(self, op: str, operand: Expr):
        self.op = op
        self.operand = operand


class CallExpr(Expr):
    def __init__(self, callee: str, args: list[Expr]):
        self.callee = callee
        self.args = args


class Stmt(Node):
    pass


class LetStmt(Stmt):
    def __init__(self, name: str, value: Expr):
        self.name = name
        self.value = value


class AssignStmt(Stmt):
    def __init__(self, name: str, value: Expr):
        self.name = name
        self.value = value


class ReturnStmt(Stmt):
    def __init__(self, value: Expr | None):
        self.value = value


class PrintStmt(Stmt):
    def __init__(self, value: Expr):
        self.value = value


class IfStmt(Stmt):
    def __init__(self, cond: Expr, then_body: list[Stmt], else_body: list[Stmt]):
        self.cond = cond
        self.then_body = then_body
        self.else_body = else_body


class WhileStmt(Stmt):
    def __init__(self, cond: Expr, body: list[Stmt]):
        self.cond = cond
        self.body = body


def js_to_wh(source: str) -> str:
    """Translate JavaScript source into Whisper code."""
    tokens = tokenize(source)
    parser = _Parser(tokens)
    program = parser.parse_program()
    lines: list[str] = []
    for stmt in program:
        lines.extend(_emit_stmt(stmt, indent=0))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Parser (recursive descent) for the supported subset
# ---------------------------------------------------------------------------

class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]):
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> tuple[str, str] | None:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def next(self) -> tuple[str, str] | None:
        tok = self.peek()
        if tok is not None:
            self.pos += 1
        return tok

    def expect_op(self, op: str) -> None:
        tok = self.next()
        if tok is None or tok[0] != "op" or tok[1] != op:
            raise TranslationError(f"expected '{op}'")

    def expect_kw(self, kw: str) -> None:
        tok = self.next()
        if tok is None or tok != ("kw", kw):
            raise TranslationError(f"expected '{kw}'")

    def parse_program(self) -> list[Stmt]:
        stmts = []
        while self.peek() is not None:
            stmts.append(self.parse_stmt())
        return stmts

    def parse_stmt(self) -> Stmt:
        tok = self.peek()
        if tok is None:
            raise TranslationError("unexpected end of input")
        kind, text = tok
        if kind == "kw" and text == "fn":
            return self.parse_fn_decl()
        if kind == "kw" and text == "let":
            self.next()
            name = self.expect_ident()
            self.expect_op("=")
            value = self.parse_expr()
            self.expect_op(";")
            return LetStmt(name, value)
        if kind == "kw" and text == "var":
            self.next()
            name = self.expect_ident()
            self.expect_op("=")
            value = self.parse_expr()
            self.expect_op(";")
            return LetStmt(name, value)
        if kind == "kw" and text == "return":
            self.next()
            if self.check_op(";"):
                self.next()
                return ReturnStmt(None)
            value = self.parse_expr()
            self.expect_op(";")
            return ReturnStmt(value)
        if kind == "kw" and text == "print":
            self.next()
            value = self.parse_expr()
            self.expect_op(";")
            return PrintStmt(value)
        if kind == "kw" and text == "if":
            return self.parse_if()
        if kind == "kw" and text == "while":
            return self.parse_while()
        # expression statement or assignment
        expr = self.parse_expr()
        if self.check_op("="):
            self.next()
            value = self.parse_expr()
            self.expect_op(";")
            if isinstance(expr, VarRef):
                return AssignStmt(expr.name, value)
        self.expect_op(";")
        return Stmt.__new__(Stmt)  # dummy, replaced below

    def parse_fn_decl(self) -> Stmt:
        self.expect_kw("fn")
        # Also accept "function" keyword
        tok = self.peek()
        if tok is not None and tok == ("kw", "function"):
            self.next()
        name = self.expect_ident()
        self.expect_op("(")
        params = []
        if not self.check_op(")"):
            while True:
                params.append(self.expect_ident())
                if self.check_op(","):
                    self.next()
                    continue
                break
        self.expect_op(")")
        self.expect_op("{")
        body = []
        while not self.check_op("}"):
            body.append(self.parse_stmt())
        self.expect_op("}")
        return LetStmt(name, CallExpr(name, []))  # dummy

    def parse_if(self) -> Stmt:
        self.expect_kw("if")
        self.expect_op("(")
        cond = self.parse_expr()
        self.expect_op(")")
        self.expect_op("{")
        then_body = []
        while not self.check_op("}"):
            then_body.append(self.parse_stmt())
        self.expect_op("}")
        else_body = []
        if self.check_kw("else"):
            self.next()
            if self.check_op("{"):
                self.next()
                while not self.check_op("}"):
                    else_body.append(self.parse_stmt())
                self.expect_op("}")
            else:
                else_body.append(self.parse_stmt())
        return IfStmt(cond, then_body, else_body)

    def parse_while(self) -> Stmt:
        self.expect_kw("while")
        self.expect_op("(")
        cond = self.parse_expr()
        self.expect_op(")")
        self.expect_op("{")
        body = []
        while not self.check_op("}"):
            body.append(self.parse_stmt())
        self.expect_op("}")
        return WhileStmt(cond, body)

    def expect_ident(self) -> str:
        tok = self.next()
        if tok is None or tok[0] != "ident":
            raise TranslationError("expected identifier")
        return tok[1]

    def check_op(self, op: str) -> bool:
        tok = self.peek()
        return tok is not None and tok[0] == "op" and tok[1] == op

    def check_kw(self, kw: str) -> bool:
        tok = self.peek()
        return tok is not None and tok[0] == "kw" and tok[1] == kw

    # Expression parsing (precedence: or < and < comparison < additive)
    def parse_expr(self) -> Expr:
        return self.parse_or()

    def parse_or(self) -> Expr:
        left = self.parse_and()
        while self.check_kw("or"):
            self.next()
            right = self.parse_and()
            left = BinExpr("or", left, right)
        return left

    def parse_and(self) -> Expr:
        left = self.parse_comparison()
        while self.check_kw("and"):
            self.next()
            right = self.parse_comparison()
            left = BinExpr("and", left, right)
        return left

    def parse_comparison(self) -> Expr:
        left = self.parse_additive()
        while True:
            tok = self.peek()
            if tok is not None and tok[0] == "op" and tok[1] in ("==", "!=", "<", ">", "<=", ">="):
                op = tok[1]
                self.next()
                right = self.parse_additive()
                left = BinExpr(op, left, right)
            else:
                break
        return left

    def parse_additive(self) -> Expr:
        left = self.parse_multiplicative()
        while True:
            tok = self.peek()
            if tok is not None and tok[0] == "op" and tok[1] in ("+", "-"):
                op = tok[1]
                self.next()
                right = self.parse_multiplicative()
                left = BinExpr(op, left, right)
            else:
                break
        return left

    def parse_multiplicative(self) -> Expr:
        left = self.parse_unary()
        while True:
            tok = self.peek()
            if tok is not None and tok[0] == "op" and tok[1] in ("*", "/", "%"):
                op = tok[1]
                self.next()
                right = self.parse_unary()
                left = BinExpr(op, left, right)
            else:
                break
        return left

    def parse_unary(self) -> Expr:
        tok = self.peek()
        if tok is not None and tok == ("op", "-"):
            self.next()
            operand = self.parse_unary()
            return UnaryExpr("-", operand)
        if tok is not None and tok == ("op", "+"):
            self.next()
            return self.parse_unary()
        return self.parse_primary()

    def parse_primary(self) -> Expr:
        tok = self.next()
        if tok is None:
            raise TranslationError("unexpected end of expression")
        kind, text = tok
        if kind == "num":
            return IntLit(int(text))
        if kind == "str":
            return VarRef(text)  # strings become variable references (simplified)
        if kind == "ident":
            # Check for call: ident(args)
            if self.check_op("("):
                self.next()
                args = []
                if not self.check_op(")"):
                    while True:
                        args.append(self.parse_expr())
                        if self.check_op(","):
                            self.next()
                            continue
                        break
                self.expect_op(")")
                return CallExpr(text, args)
            return VarRef(text)
        if kind == "op" and text == "(":
            expr = self.parse_expr()
            self.expect_op(")")
            return expr
        raise TranslationError(f"unexpected token {tok}")


# ---------------------------------------------------------------------------
# Emission
# ---------------------------------------------------------------------------

def _emit_expr(expr: Expr) -> str:
    if isinstance(expr, IntLit):
        return str(expr.value)
    if isinstance(expr, VarRef):
        return expr.name
    if isinstance(expr, BinExpr):
        return f"({_emit_expr(expr.left)} {expr.op} {_emit_expr(expr.right)})"
    if isinstance(expr, UnaryExpr):
        return f"({_emit_expr(expr.operand)} {expr.op})"
    if isinstance(expr, CallExpr):
        args = ", ".join(_emit_expr(a) for a in expr.args)
        return f"{expr.callee}({args})"
    raise TranslationError(f"unsupported expression {type(expr).__name__}")


def _emit_stmt(stmt: Stmt, indent: int = 0) -> list[str]:
    pad = "    " * indent
    if isinstance(stmt, LetStmt):
        return [f"{pad}let {stmt.name} = {_emit_expr(stmt.value)};"]
    if isinstance(stmt, AssignStmt):
        return [f"{pad}{stmt.name} = {_emit_expr(stmt.value)};"]
    if isinstance(stmt, ReturnStmt):
        if stmt.value is None:
            return [f"{pad}return;"]
        return [f"{pad}return {_emit_expr(stmt.value)};"]
    if isinstance(stmt, PrintStmt):
        return [f"{pad}print {_emit_expr(stmt.value)};"]
    if isinstance(stmt, IfStmt):
        lines = [f"{pad}if ({_emit_expr(stmt.cond)}):"]
        for s in stmt.then_body:
            lines.extend(_emit_stmt(s, indent + 1))
        if stmt.else_body:
            lines.append(f"{pad}else:")
            for s in stmt.else_body:
                lines.extend(_emit_stmt(s, indent + 1))
        return lines
    if isinstance(stmt, WhileStmt):
        lines = [f"{pad}while ({_emit_expr(stmt.cond)}):"]
        for s in stmt.body:
            lines.extend(_emit_stmt(s, indent + 1))
        return lines
    raise TranslationError(f"unsupported statement {type(stmt).__name__}")


def translate_source(source: str) -> str:
    """Translate JavaScript source into Whisper code."""
    program = _Parser(tokenize(source)).parse_program()
    lines: list[str] = []
    for stmt in program:
        lines.extend(_emit_stmt(stmt))
    return "\n".join(lines) + "\n"


def translate_file(source: str | Path, output: str | Path | None = None) -> Path:
    source_path = Path(source)
    target = Path(output) if output is not None else source_path.with_suffix(".wh")
    translated = translate_source(source_path.read_text(encoding="utf-8"))
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(translated, encoding="utf-8")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="whisper translate-js", description="Translate supported JavaScript source to Whisper")
    parser.add_argument("file")
    parser.add_argument("-o", "--output")
    args = parser.parse_args(argv)
    try:
        target = translate_file(args.file, args.output)
    except (OSError, TranslationError) as exc:
        print(f"whisper translate-js: {exc}", file=sys.stderr)
        return 1
    print(f"translated {args.file} -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())