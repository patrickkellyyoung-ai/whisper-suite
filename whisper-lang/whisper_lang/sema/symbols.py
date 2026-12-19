"""Lexical bindings with nearest-scope lookup and immutable declaration identity."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    # Do not let the adjacent language types.py shadow Python's standard library.
    sys.path.pop(0)

from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Iterator, Mapping

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.ast_nodes import Expr, Span, TypeRef
from whisper_lang.frontend.tokens import TokenKind, classify_identifier, is_ident_continue, is_ident_start


class SymbolError(ValueError):
    pass


class SymbolKind(str, Enum):
    VARIABLE = "variable"
    FUNCTION = "function"
    STRUCT = "struct"
    ENUM = "enum"
    TRAIT = "trait"
    MODULE = "module"


def _identifier(name: str) -> None:
    if (not isinstance(name, str) or not name or not is_ident_start(name[0])
            or not all(is_ident_continue(char) for char in name[1:])
            or classify_identifier(name) is not TokenKind.IDENT):
        raise SymbolError(f"invalid binding identifier: {name!r}")


@dataclass(frozen=True)
class Symbol:
    name: str
    kind: SymbolKind = SymbolKind.VARIABLE
    declaration: Expr | None = None
    span: Span | None = None
    mutable: bool = False
    type_ref: TypeRef | None = None

    def __post_init__(self) -> None:
        _identifier(self.name)
        if not isinstance(self.kind, SymbolKind):
            raise SymbolError("symbol kind must be a SymbolKind")
        if self.declaration is not None and not isinstance(self.declaration, Expr):
            raise SymbolError("declaration must be an AST node")
        if self.span is not None and not isinstance(self.span, Span):
            raise SymbolError("symbol span must be an AST Span")
        if self.span is None and self.declaration is not None:
            object.__setattr__(self, "span", self.declaration.span)
        if type(self.mutable) is not bool:
            raise SymbolError("symbol mutability must be boolean")
        if self.type_ref is not None and not isinstance(self.type_ref, TypeRef):
            raise SymbolError("symbol type_ref must be an AST TypeRef")


class DuplicateSymbolError(SymbolError):
    def __init__(self, previous: Symbol, attempted: Symbol, scope_name: str):
        self.previous = previous
        self.attempted = attempted
        self.scope_name = scope_name
        location = f" at {previous.span.label()}" if previous.span is not None else ""
        super().__init__(f"duplicate symbol {attempted.name!r} in scope {scope_name!r}; "
                         f"previous declaration{location}")


class UndefinedSymbolError(SymbolError):
    def __init__(self, name: str, scope_name: str):
        self.name = name
        self.scope_name = scope_name
        super().__init__(f"undefined symbol {name!r} in lexical scope {scope_name!r}")


class Scope:
    """One lexical namespace for all binding kinds; children may shadow parents."""

    def __init__(self, parent: Scope | None = None, *, name: str = "block"):
        if parent is not None and not isinstance(parent, Scope):
            raise SymbolError("scope parent must be a Scope")
        if not isinstance(name, str) or not name.strip():
            raise SymbolError("scope name must be non-empty")
        self._parent = parent
        self.name = name
        self._symbols: dict[str, Symbol] = {}

    @property
    def parent(self) -> Scope | None:
        return self._parent

    @property
    def symbols(self) -> Mapping[str, Symbol]:
        return MappingProxyType(self._symbols)

    def child(self, name: str = "block") -> Scope:
        return Scope(self, name=name)

    def declare(self, symbol: Symbol) -> Symbol:
        if not isinstance(symbol, Symbol):
            raise SymbolError("declare requires a Symbol")
        previous = self._symbols.get(symbol.name)
        if previous is not None:
            raise DuplicateSymbolError(previous, symbol, self.name)
        self._symbols[symbol.name] = symbol
        return symbol

    def define(
        self, name: str, kind: SymbolKind | str = SymbolKind.VARIABLE, *,
        declaration: Expr | None = None, span: Span | None = None,
        mutable: bool = False, type_ref: TypeRef | None = None,
    ) -> Symbol:
        try:
            binding_kind = SymbolKind(kind)
        except (ValueError, TypeError) as exc:
            raise SymbolError(f"unknown symbol kind: {kind!r}") from exc
        return self.declare(Symbol(name, binding_kind, declaration, span, mutable, type_ref))

    def lookup_local(self, name: str) -> Symbol | None:
        _identifier(name)
        return self._symbols.get(name)

    def lookup(self, name: str) -> Symbol | None:
        """Return the nearest binding, or None for an explicitly absent name."""
        _identifier(name)
        scope: Scope | None = self
        while scope is not None:
            symbol = scope._symbols.get(name)
            if symbol is not None:
                return symbol
            scope = scope.parent
        return None

    def resolve(self, name: str) -> Symbol:
        symbol = self.lookup(name)
        if symbol is None:
            raise UndefinedSymbolError(name, self.name)
        return symbol


class SymbolTable:
    def __init__(self, name: str = "module"):
        self.root = Scope(name=name)
        self._current = self.root

    @property
    def current(self) -> Scope:
        return self._current

    def push(self, name: str = "block") -> Scope:
        self._current = self.current.child(name)
        return self.current

    def pop(self) -> Scope:
        exited = self.current
        if exited.parent is None:
            raise SymbolError("cannot pop the root lexical scope")
        self._current = exited.parent
        return exited

    @contextmanager
    def enter(self, name: str = "block") -> Iterator[Scope]:
        previous = self.current
        entered = self.push(name)
        try:
            yield entered
        finally:
            self._current = previous

    def define(self, name: str, kind: SymbolKind | str = SymbolKind.VARIABLE, **attributes) -> Symbol:
        return self.current.define(name, kind, **attributes)

    def lookup(self, name: str) -> Symbol | None:
        return self.current.lookup(name)

    def resolve(self, name: str) -> Symbol:
        return self.current.resolve(name)


def main() -> int:
    import pytest

    code = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" /
                           "test_whisp_026_symbols.py"), "-q", "-s"])
    if code == 0:
        print("WHISP-026 PASS: nested AST bindings, shadowing, duplicates and scope isolation verified")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
