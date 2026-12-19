"""Lexical local-borrow subset: shared readers or one exclusive mutable loan.

Compiler passes can use the stateful API with resolved lexical bindings. The
source adapter intentionally accepts only scalar declarations, local reference
declarations/access, assignments, and zero-argument function/conditional scopes;
unsupported syntax is diagnosed rather than assumed safe. No NLL or reborrowing.
"""
from __future__ import annotations

import sys
if __name__ == "__main__":
    # The sibling types.py is not the standard-library types module.
    sys.path.pop(0)

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.ast_nodes import Span
from whisper_lang.frontend.lexer import Token, tokenize
from whisper_lang.sema.symbols import Symbol, SymbolError, SymbolTable


class BorrowError(ValueError):
    def __init__(self, code: str, message: str, span: Span | None = None,
                 previous: Span | None = None):
        self.code, self.span, self.previous = code, span, previous
        location = f" at {span.label()}" if span is not None else ""
        super().__init__(message + location)


@dataclass(frozen=True)
class Loan:
    id: int
    symbol: Symbol
    mutable: bool
    depth: int
    span: Span | None


class BorrowChecker:
    def __init__(self):
        self.symbols = SymbolTable()
        self._loans: dict[int, Loan] = {}
        self._references: dict[int, Loan] = {}
        self._depth = 0
        self._next_id = 0

    def declare(self, name: str, *, mutable: bool = False, span: Span | None = None) -> Symbol:
        try:
            return self.symbols.define(name, mutable=mutable, span=span)
        except SymbolError as exc:
            raise BorrowError("BAD_DECLARATION", str(exc), span) from exc

    def _resolve(self, name: str, span: Span | None) -> Symbol:
        try:
            return self.symbols.current.resolve(name)
        except SymbolError as exc:
            raise BorrowError("UNDEFINED", str(exc), span) from exc

    def _active(self, symbol: Symbol) -> list[Loan]:
        return [loan for loan in self._loans.values() if loan.symbol is symbol]

    def borrow(self, name: str, *, mutable: bool = False, reference: str | None = None,
               span: Span | None = None) -> Loan:
        if type(mutable) is not bool:
            raise BorrowError("BAD_MUTABILITY", "loan mutability must be boolean", span)
        symbol = self._resolve(name, span)
        if id(symbol) in self._references:
            raise BorrowError("REBORROW_UNSUPPORTED", "local subset does not support reborrowing", span)
        if mutable and not symbol.mutable:
            raise BorrowError("IMMUTABLE_BINDING", f"cannot mutably borrow immutable {name!r}", span, symbol.span)
        active = self._active(symbol)
        conflict = next((loan for loan in active if mutable or loan.mutable), None)
        if conflict is not None:
            raise BorrowError("BORROW_CONFLICT", f"conflicting loan of {name!r}", span, conflict.span)
        ref = self.declare(reference, span=span) if reference is not None else None
        self._next_id += 1
        loan = Loan(self._next_id, symbol, mutable, self._depth, span)
        self._loans[loan.id] = loan
        if ref is not None:
            self._references[id(ref)] = loan
        return loan

    def _live(self, loan: Loan) -> None:
        if not isinstance(loan, Loan) or self._loans.get(loan.id) is not loan:
            raise BorrowError("EXPIRED_LOAN", "loan is not active in this checker")

    def release(self, loan: Loan) -> None:
        self._live(loan)
        del self._loans[loan.id]

    def read(self, name: str, *, span: Span | None = None) -> None:
        symbol = self._resolve(name, span)
        conflict = next((loan for loan in self._active(symbol) if loan.mutable), None)
        if conflict is not None:
            raise BorrowError("READ_CONFLICT", f"cannot read exclusively borrowed {name!r}", span, conflict.span)

    def assign(self, name: str, *, span: Span | None = None) -> None:
        symbol = self._resolve(name, span)
        if not symbol.mutable:
            raise BorrowError("IMMUTABLE_BINDING", f"cannot assign immutable {name!r}", span, symbol.span)
        active = self._active(symbol)
        if active:
            raise BorrowError("WRITE_CONFLICT", f"cannot assign borrowed {name!r}", span, active[0].span)

    def access_reference(self, name: str, *, write: bool = False, span: Span | None = None) -> None:
        symbol = self._resolve(name, span)
        loan = self._references.get(id(symbol))
        if loan is None:
            raise BorrowError("NOT_A_REFERENCE", f"{name!r} is not a local reference", span)
        self._live(loan)
        if write and not loan.mutable:
            raise BorrowError("SHARED_WRITE", "cannot write through a shared reference", span, loan.span)

    def enter_scope(self) -> None:
        self.symbols.push()
        self._depth += 1

    def leave_scope(self) -> None:
        if self._depth == 0:
            raise BorrowError("ROOT_SCOPE", "cannot exit the root borrow scope")
        ids = [loan.id for loan in self._loans.values() if loan.depth == self._depth]
        for loan_id in ids:
            del self._loans[loan_id]
        local_symbols = self.symbols.current.symbols.values()
        for symbol in local_symbols:
            self._references.pop(id(symbol), None)
        self.symbols.pop()
        self._depth -= 1

    @contextmanager
    def scope(self):
        self.enter_scope()
        try:
            yield self
        finally:
            self.leave_scope()

    def _value(self, tokens: list[Token], span: Span) -> None:
        if len(tokens) == 2 and tokens[0].lexeme == "*":
            self.access_reference(tokens[1].lexeme, span=span)
        elif len(tokens) == 1 and tokens[0].kind == "IDENT":
            symbol = self._resolve(tokens[0].lexeme, span)
            if id(symbol) in self._references:
                raise BorrowError("REFERENCE_ESCAPE", "reference copying/escape is outside the local subset", span)
            self.read(symbol.name, span=span)
        elif len(tokens) == 1 and (tokens[0].kind in ("NUMBER", "STRING")
                                  or tokens[0].lexeme in ("true", "false", "none")):
            return
        else:
            raise BorrowError("UNSUPPORTED_SYNTAX", "unsupported local borrow expression", span)

    def _statement(self, tokens: list[Token]) -> None:
        words = [token.lexeme for token in tokens]
        first = tokens[0].span
        span = Span(first.start, tokens[-1].span.end, first.line, first.col)
        if words in (["if", "true", ":"], ["if", "false", ":"], ["else", ":"]):
            return
        if len(words) == 5 and words[0] in ("fun", "fn") and words[2:] == ["(", ")", ":"]:
            return
        if words[0] in ("let", "var"):
            offset = 2 if words[:2] == ["let", "mut"] else 1
            mutable = words[0] == "var" or offset == 2
            if len(words) < offset + 3 or words[offset + 1] != "=":
                raise BorrowError("UNSUPPORTED_SYNTAX", "expected local declaration with initializer", span)
            name, values = words[offset], tokens[offset + 2:]
            if values[0].lexeme == "&":
                is_mut = len(values) > 1 and values[1].lexeme == "mut"
                if len(values) != (3 if is_mut else 2):
                    raise BorrowError("UNSUPPORTED_SYNTAX", "borrow must target one local binding", span)
                self.borrow(values[-1].lexeme, mutable=is_mut, reference=name, span=span)
            else:
                self._value(values, span)
                self.declare(name, mutable=mutable, span=span)
        elif len(words) >= 3 and words[1] == "=":
            self._value(tokens[2:], span)
            self.assign(words[0], span=span)
        elif len(words) >= 4 and words[0] == "*" and words[2] == "=":
            self._value(tokens[3:], span)
            self.access_reference(words[1], write=True, span=span)
        else:
            self._value(tokens, span)

    def check_source(self, source: str) -> list[BorrowError]:
        """Check a fresh source unit; this checker cannot be reused after declarations."""
        if self.symbols.current.symbols or self._depth:
            raise BorrowError("DIRTY_CHECKER", "source checking requires a fresh checker")
        errors: list[BorrowError] = []
        statement: list[Token] = []
        for token in tokenize(source):
            if token.kind == "INDENT":
                self.enter_scope()
            elif token.kind == "DEDENT":
                self.leave_scope()
            elif token.kind in ("NEWLINE", "EOF"):
                if statement:
                    try:
                        self._statement(statement)
                    except BorrowError as exc:
                        errors.append(exc)
                    statement = []
            else:
                statement.append(token)
        return errors


def main() -> int:
    import pytest

    rc = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "test_whisp_041_borrows.py"), "-q"])
    if rc == 0:
        print("WHISP041_BORROWS_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
