"""Actual lexical shared/exclusive loan enforcement and source-subset checks."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from whisper_lang.frontend.ast_nodes import Span
from whisper_lang.sema.borrows import BorrowChecker, BorrowError


def test_multiple_shared_and_exclusive_after_release():
    checker = BorrowChecker()
    checker.declare("x", mutable=True)
    first, second = checker.borrow("x"), checker.borrow("x")
    checker.read("x")
    with pytest.raises(BorrowError) as error:
        checker.borrow("x", mutable=True)
    assert error.value.code == "BORROW_CONFLICT"
    checker.release(first)
    with pytest.raises(BorrowError):
        checker.assign("x")
    checker.release(second)
    exclusive = checker.borrow("x", mutable=True, reference="r")
    checker.access_reference("r", write=True)
    for action in (lambda: checker.read("x"), lambda: checker.assign("x"),
                   lambda: checker.borrow("x"), lambda: checker.borrow("x", mutable=True)):
        with pytest.raises(BorrowError):
            action()
    checker.release(exclusive)
    checker.assign("x")


def test_immutable_bindings_and_shared_reference_writes():
    checker = BorrowChecker()
    checker.declare("x")
    with pytest.raises(BorrowError) as error:
        checker.borrow("x", mutable=True)
    assert error.value.code == "IMMUTABLE_BINDING"
    checker.borrow("x", reference="r")
    checker.access_reference("r")
    with pytest.raises(BorrowError) as error:
        checker.access_reference("r", write=True)
    assert error.value.code == "SHARED_WRITE"
    with pytest.raises(BorrowError):
        checker.borrow("missing")


def test_scopes_release_inner_loans_preserve_outer_and_shadow_identity():
    checker = BorrowChecker()
    checker.declare("x", mutable=True)
    outer = checker.borrow("x")
    with checker.scope():
        checker.declare("x", mutable=True)
        checker.borrow("x", mutable=True, reference="inner")
        checker.access_reference("inner", write=True)
        with checker.scope():
            checker.declare("y", mutable=True)
            checker.borrow("y", mutable=True)
    with pytest.raises(BorrowError):
        checker.borrow("x", mutable=True)
    checker.release(outer)
    with checker.scope():
        inner = checker.borrow("x", mutable=True)
    checker.assign("x")
    with pytest.raises(BorrowError) as error:
        checker.release(inner)
    assert error.value.code == "EXPIRED_LOAN"


def test_failure_is_atomic_and_exception_scope_unwinds():
    checker = BorrowChecker()
    checker.declare("x", mutable=True)
    checker.declare("duplicate")
    with pytest.raises(BorrowError):
        checker.borrow("x", mutable=True, reference="duplicate")
    checker.assign("x")
    with pytest.raises(RuntimeError):
        with checker.scope():
            checker.borrow("x", mutable=True)
            raise RuntimeError("abort scope")
    checker.assign("x")
    with pytest.raises(BorrowError):
        checker.leave_scope()


def test_conflict_diagnostic_keeps_both_spans():
    checker = BorrowChecker()
    checker.declare("x", mutable=True)
    previous, current = Span(10, 12, 2, 5), Span(20, 25, 3, 7)
    checker.borrow("x", span=previous)
    with pytest.raises(BorrowError) as error:
        checker.borrow("x", mutable=True, span=current)
    assert error.value.span == current and error.value.previous == previous
    assert "3:7" in str(error.value)


def test_actual_source_shared_mutable_conflict_and_lexical_release():
    errors = BorrowChecker().check_source(
        "var x = 1\nlet a = &x\nlet b = &x\nlet c = &mut x\nx = 3\n")
    assert [error.code for error in errors] == ["BORROW_CONFLICT", "WRITE_CONFLICT"]
    assert errors[0].span.line == 4 and errors[0].previous.line == 2
    valid = "var x = 1\nif true:\n    let r = &mut x\n    *r = 2\nx = 3\n"
    assert BorrowChecker().check_source(valid) == []
    exclusive = BorrowChecker().check_source("var x = 1\nlet r = &mut x\nlet other = &x\n")
    assert [error.code for error in exclusive] == ["BORROW_CONFLICT"]


def test_unsupported_escape_and_expression_are_not_assumed_safe():
    errors = BorrowChecker().check_source("var x = 1\nlet r = &x\nlet copy = r\nlet z = x + 2\n")
    assert [error.code for error in errors] == ["REFERENCE_ESCAPE", "UNSUPPORTED_SYNTAX"]
    checker = BorrowChecker()
    checker.declare("x", mutable=True)
    checker.borrow("x", reference="r")
    with pytest.raises(BorrowError) as error:
        checker.borrow("r")
    assert error.value.code == "REBORROW_UNSUPPORTED"


def main() -> int:
    rc = pytest.main([__file__, "-q"])
    if rc == 0:
        print("WHISP041_BORROWS_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
