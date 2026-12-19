"""WHISP-046 acceptance: fully typed HIR ready for lowering."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend import ast_nodes as A  # noqa: E402
from whisper_lang.sema.hir import HirBinary, HirError, HirFn, HirName, build_hir  # noqa: E402
from whisper_lang.sema import types as T  # noqa: E402


def S():
    return A.Span(0, 1, 1, 1)


def _int_type():
    return A.NamedType(span=S(), name="Int")


def _fn(name, params, body, ret="Int"):
    return A.FnDecl(
        span=S(), name=name,
        params=[A.Param(span=S(), name=p, type=_int_type() if ty == "Int" else None)
                for p, ty in params],
        body=A.Block(span=S(), body=body),
        return_type=_int_type() if ret == "Int" else None,
        is_public=True)


def _add_fn():
    return _fn("add", [("a", "Int"), ("b", "Int")],
               [A.Return(span=S(), value=A.Binary(
                   span=S(), left=A.Name(span=S(), ident="a"), op="+",
                   right=A.Name(span=S(), ident="b")))])


def test_typed_hir_ready_for_lowering():
    mod = build_hir([_add_fn()])
    assert mod.errors == []
    assert mod.verify() == []
    assert mod.require_ready() is mod
    fn = mod.items[0]
    assert isinstance(fn, HirFn) and fn.symbol is not None
    assert str(fn.returns) == "Int"
    ret = fn.body.body[0]
    assert isinstance(ret.value, HirBinary)
    assert str(ret.value.type) == "Int"
    assert all(isinstance(n, HirName) and n.symbol is not None
               for n in mod.walk() if isinstance(n, HirName))
    assert {p.symbol.name for p in fn.params} == {"a", "b"}
    assert all(str(p.type) == "Int" for p in fn.params)


def test_literal_types_inferred():
    fn = _fn("make", [], [A.Return(span=S(), value=A.Literal(span=S(), value=42, kind="int"))])
    mod = build_hir([fn])
    assert mod.require_ready() is mod
    assert str(mod.items[0].body.body[0].value.type) == "Int"


def test_unresolved_name_is_diagnostic_not_guess():
    fn = _fn("main", [], [A.Return(span=S(), value=A.Name(span=S(), ident="ghost"))])
    mod = build_hir([fn])
    assert mod.errors, "unresolved name must produce an error diagnostic"
    assert mod.verify()
    with pytest.raises(HirError):
        mod.require_ready()


def test_type_mismatch_is_diagnostic():
    fn = _fn("main", [], [A.Return(span=S(), value=A.Binary(
        span=S(), left=A.Literal(span=S(), value=1, kind="int"), op="+",
        right=A.Literal(span=S(), value=True, kind="bool")))])
    mod = build_hir([fn])
    assert mod.errors, "Int + Bool must not type-check"


def test_move_then_use_is_error_and_drop_plan_present():
    # let xs = [1,2]; let ys = xs; return xs  -> use-after-move diagnostic
    body = [
        A.Let(span=S(), name="xs", mutable=False, type_annotation=None,
              value=A.ListLit(span=S(), items=[A.Literal(span=S(), value=1, kind="int")])),
        A.Let(span=S(), name="ys", mutable=False, type_annotation=None,
              value=A.Name(span=S(), ident="xs")),
        A.Return(span=S(), value=A.Name(span=S(), ident="xs")),
    ]
    fn = _fn("main", [], body, ret=None)
    mod = build_hir([fn])
    assert mod.errors, "use after move must be diagnosed"
    # A clean variant (return ys) is ready and carries a drop plan.
    body2 = [
        A.Let(span=S(), name="xs", mutable=False, type_annotation=None,
              value=A.ListLit(span=S(), items=[A.Literal(span=S(), value=1, kind="int")])),
        A.Let(span=S(), name="ys", mutable=False, type_annotation=None,
              value=A.Name(span=S(), ident="xs")),
    ]
    mod2 = build_hir([_fn("main2", [], body2, ret=None)])
    assert mod2.require_ready() is mod2
    block = mod2.items[0].body
    assert [d.var_name for d in block.drops] == ["ys"]


def test_empty_module_and_bad_items():
    mod = build_hir([])
    assert mod.require_ready() is mod and mod.items == []
    with pytest.raises(HirError):
        build_hir("not-a-sequence")


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: HIR annotates symbols/types/drop plans; ready_for_lowering gate enforced")
        print("WHISP-046 PASS: typed semantic AST (HIR) annotator")
    raise SystemExit(rc)
