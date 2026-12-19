"""WHISP-011: AST traversal order and pretty-print stay deterministic."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend.ast_nodes import (
    AstError,
    Binary,
    Block,
    EnumPat,
    FnDecl,
    Let,
    ListLit,
    Literal,
    MatchExpr,
    MatchArm,
    Name,
    OptionalType,
    Param,
    Pipe,
    Return,
    Span,
    StructDecl,
    Field,
    NamedType,
    Wildcard,
    pretty,
    walk,
)


def S(start: int, end: int, line: int = 1) -> Span:
    return Span(start, end, line, 1)


def test_walk_is_preorder_and_pretty_is_stable():
    expr = Pipe(
        S(0, 12),
        ListLit(S(0, 5), [Literal(S(1, 2), 1, "int"), Literal(S(3, 4), 2, "int")]),
        Name(S(8, 12), "sum"),
    )
    stmt = Let(S(0, 20), "total", expr, False, OptionalType(S(6, 10), NamedType(S(7, 10), "Int")))
    order = [type(node).__name__ for node in walk(stmt)]
    assert order == ["Let", "OptionalType", "NamedType", "Pipe", "ListLit", "Literal", "Literal", "Name"]
    dumped = pretty(stmt)
    assert dumped == pretty(stmt)
    assert dumped.splitlines()[0].startswith("Let ")
    assert "Pipe " in dumped
    assert dumped.index("ListLit") < dumped.index("sum")


def test_function_match_and_struct_round_trip_shape():
    arm_some = MatchArm(S(10, 20), EnumPat(S(10, 14), "Some", [BindName()]), Name(S(16, 20), "value"))
    # BindName helper below is Bind
    tree = FnDecl(
        S(0, 40),
        "first",
        [Param(S(6, 12), "item", NamedType(S(11, 12), "Int"))],
        Block(S(14, 40), [
            Return(S(16, 38), MatchExpr(S(23, 38), Name(S(23, 27), "item"), [arm_some]))
        ]),
        None,
        True,
    )
    names = [type(node).__name__ for node in walk(tree)]
    assert names[0] == "FnDecl"
    assert "MatchExpr" in names and "EnumPat" in names
    text = pretty(tree)
    assert "name='first'" in text
    assert "is_public=True" in text
    point = StructDecl(
        S(0, 30, 3),
        "Point",
        [Field(S(8, 16, 4), "x", NamedType(S(10, 13, 4), "Int"))],
        True,
    )
    struct_text = pretty(point)
    assert "StructDecl 3:1:0-30" in struct_text
    assert "Field 4:1:8-16 name='x'" in struct_text


def BindName():
    return __import__("whisper_lang.frontend.ast_nodes", fromlist=["Bind"]).Bind(S(10, 14), "value")


def test_invalid_span_and_blank_names_fail():
    try:
        Span(3, 2)
        raise AssertionError("an inverted span must fail")
    except AstError as exc:
        assert "span" in str(exc)
    try:
        Name(S(0, 1), "")
        raise AssertionError("a blank name must fail")
    except AstError as exc:
        assert "empty" in str(exc)
    try:
        Wildcard(Span(0, 0, 0, 1))
        raise AssertionError("line 0 must fail")
    except AstError as exc:
        assert "line" in str(exc)
