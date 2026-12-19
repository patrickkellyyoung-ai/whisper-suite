import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.frontend.ast_nodes import Let, Literal, Span
from whisper_lang.sema.symbols import (
    DuplicateSymbolError, Scope, Symbol, SymbolError, SymbolKind, SymbolTable, UndefinedSymbolError,
)


def test_nested_ast_bindings_resolve_nearest_and_restore_outer_symbol():
    table = SymbolTable("app")
    outer_ast = Let(Span(0, 1), "value", Literal(Span(0, 1), 1), False, None)
    inner_ast = Let(Span(20, 25, 3, 5), "value", Literal(Span(20, 25), 2), True, None)
    outer = table.define("value", declaration=outer_ast)
    function = table.define("compute", SymbolKind.FUNCTION)
    with table.enter("compute body") as function_scope:
        assert table.resolve("value") is outer
        inner = table.define("value", declaration=inner_ast, mutable=True)
        with table.enter("if body"):
            assert table.resolve("value") is inner
            assert table.resolve("compute") is function
            assert table.resolve("value").span == inner_ast.span
        assert function_scope.lookup_local("value") is inner
    assert table.resolve("value") is outer
    assert table.resolve("value").declaration is outer_ast
    print("lexical AST lookup: inner line=3; restored outer line=1")


def test_all_binding_kinds_shadow_in_one_namespace_without_sibling_leaks():
    root = Scope(name="module")
    names = ["value", "compute", "Record", "Mode", "Printable", "utilities"]
    bindings = [root.define(name, kind) for name, kind in zip(names, SymbolKind)]
    left, right = root.child("left"), root.child("right")
    shadow = left.define("utilities", SymbolKind.VARIABLE)
    left.define("private_local", declaration=Let(Span(10, 11), "private_local",
                                                Literal(Span(10, 11), 7), False, None))
    assert left.resolve("utilities") is shadow
    assert right.resolve("utilities") is bindings[-1]
    assert root.lookup("private_local") is None
    assert right.lookup("private_local") is None
    for binding in bindings[:-1]:
        assert left.resolve(binding.name) is binding
    with pytest.raises(UndefinedSymbolError, match="private_local"):
        right.resolve("private_local")


def test_duplicate_diagnostic_preserves_original_declaration_and_read_only_bindings():
    scope = Scope(name="body")
    original = scope.define("name", span=Span(2, 6, 1, 3))
    with pytest.raises(DuplicateSymbolError) as error:
        scope.define("name", SymbolKind.FUNCTION, span=Span(20, 24, 2, 1))
    assert error.value.previous is original
    assert error.value.attempted.kind is SymbolKind.FUNCTION
    assert "1:3:2-6" in str(error.value)
    assert scope.resolve("name") is original
    with pytest.raises(TypeError):
        scope.symbols["other"] = original
    with pytest.raises(FrozenInstanceError):
        original.name = "changed"
    assert scope.child().define("name").name == "name"


def test_scope_unwinding_handles_errors_and_deep_capture_without_leaking_children():
    table = SymbolTable()
    captured = table.define("captured")
    with pytest.raises(RuntimeError, match="analysis failed"):
        with table.enter("function"):
            table.define("local")
            table.push("unfinished nested scope")
            raise RuntimeError("analysis failed")
    assert table.current is table.root
    assert table.lookup("local") is None
    for depth in range(40):
        table.push(f"block-{depth}")
        assert table.resolve("captured") is captured
    for _ in range(40):
        table.pop()
    with pytest.raises(SymbolError, match="root"):
        table.pop()


def test_identifier_rules_reuse_unicode_lexer_and_invalid_definitions_do_not_mutate_scope():
    scope = Scope()
    alpha = scope.define("\u03b1_1", "variable")
    assert scope.resolve("\u03b1_1") is alpha
    for name in ("", "123", "a-b", "fun", "let", "x ", None):
        with pytest.raises(SymbolError):
            scope.define(name)
    with pytest.raises(SymbolError, match="kind"):
        scope.define("bad_kind", "unknown")
    assert list(scope.symbols) == ["\u03b1_1"]
    symbol = Symbol("provided", SymbolKind.STRUCT)
    assert scope.declare(symbol) is symbol


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
