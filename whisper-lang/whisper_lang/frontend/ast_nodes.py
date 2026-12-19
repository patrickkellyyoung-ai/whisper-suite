"""Typed AST nodes for Whisper (.wh), with traversal and pretty-print (WHISP-011)."""
from __future__ import annotations

import sys
from dataclasses import dataclass, fields
from typing import Iterator, Optional, Sequence, Union


class AstError(ValueError):
    pass


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    line: int = 1
    col: int = 1

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise AstError("span end must be >= start >= 0")
        if self.line < 1 or self.col < 1:
            raise AstError("line and col must be >= 1")

    def label(self) -> str:
        return f"{self.line}:{self.col}:{self.start}-{self.end}"


Node = Union[
    "Expr", "Stmt", "Decl", "TypeRef", "Pattern", "Param", "MatchArm", "Field",
]


def _require_span(span: Span) -> Span:
    if not isinstance(span, Span):
        raise AstError("span is required")
    return span


@dataclass
class Expr:
    span: Span

    def children(self) -> tuple:
        return ()

    def header(self) -> str:
        scalars = []
        for field in fields(self):
            if field.name in {"span"}:
                continue
            value = getattr(self, field.name)
            if isinstance(value, (Expr, Stmt, Decl, TypeRef, Pattern, Param, MatchArm, Field, list, tuple)):
                continue
            scalars.append(f"{field.name}={value!r}")
        body = " ".join(scalars)
        return f"{type(self).__name__} {self.span.label()}" + (f" {body}" if body else "")


@dataclass
class Stmt(Expr):
    pass


@dataclass
class Decl(Expr):
    pass


@dataclass
class TypeRef(Expr):
    pass


@dataclass
class Pattern(Expr):
    pass


@dataclass
class Literal(Expr):
    value: object
    kind: str = "int"


@dataclass
class Name(Expr):
    ident: str = ""

    def __post_init__(self) -> None:
        parent_hook = getattr(super(), "__post_init__", None)   # Expr defines none; calling it blindly made Name unconstructible
        if parent_hook is not None:
            parent_hook()
        if not str(self.ident).strip():
            raise AstError("name is empty")


@dataclass
class Binary(Expr):
    left: object
    op: str
    right: object


@dataclass
class Pipe(Expr):
    left: object
    right: object


@dataclass
class ListLit(Expr):
    items: list


@dataclass
class Let(Stmt):
    name: str
    value: object
    mutable: bool
    type_annotation: Optional["TypeRef"]


@dataclass
class Return(Stmt):
    value: object


@dataclass
class Block(Stmt):
    body: list


@dataclass
class Param(Expr):
    name: str
    type: Optional["TypeRef"]


@dataclass
class Field(Expr):
    name: str
    type: Optional["TypeRef"]


@dataclass
class Bind(Expr):
    name: str


@dataclass
class EnumPat(Expr):
    name: str
    cases: list


@dataclass
class MatchExpr(Expr):
    subject: object
    cases: list


@dataclass
class MatchArm(Expr):
    pattern: object
    value: object


@dataclass
class OptionalType(TypeRef):
    inner: object


@dataclass
class NamedType(TypeRef):
    name: str


@dataclass
class Wildcard(Pattern):
    pass


@dataclass
class FnDecl(Decl):
    name: str
    params: list
    body: Block
    return_type: Optional["TypeRef"]
    is_public: bool


@dataclass
class StructDecl(Decl):
    name: str
    fields: list
    is_public: bool


def _iter_fields(cls) -> Iterator[str]:
    for f in fields(cls):
        yield f.name


def _traverse(node: Node) -> Iterator[Node]:
    """Yield node and all child nodes."""
    yield node
    for field_name in _iter_fields(type(node)):
        value = getattr(node, field_name, None)
        if value is None:
            continue
        if isinstance(value, Expr):          # `Node` is a typing.Union of forward refs: unusable with isinstance; all nodes derive from Expr
            yield from _traverse(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, Expr):
                    yield from _traverse(item)


def traverse(node: Node) -> Iterator[Node]:
    """Yield node and all child nodes."""
    yield from _traverse(node)


walk = traverse   # WHISP-011's public name for the same pre-order traversal


def header(node: Node) -> str:
    return node.header()


def children(node: Node) -> tuple:
    return node.children()


def pretty(node: Node) -> str:
    """Deterministic pretty-print of a node and its subtree."""
    lines = []
    for n in traverse(node):
        lines.append(n.header())
    return "\n".join(lines)


__all__ = [
    "AstError",
    "Span",
    "Node",
    "_require_span",
    "_iter_fields",
    "_traverse",
    "traverse",
    "header",
    "children",
    "pretty",
    "Expr",
    "Stmt",
    "Decl",
    "TypeRef",
    "Pattern",
    "Literal",
    "Name",
    "Binary",
    "Pipe",
    "ListLit",
    "Let",
    "Return",
    "Block",
    "Param",
    "Field",
    "Bind",
    "EnumPat",
    "MatchExpr",
    "FnDecl",
    "StructDecl",
    "MatchArm",
    "OptionalType",
    "NamedType",
    "Wildcard",
    "TypeRef",
    "walk",
]
