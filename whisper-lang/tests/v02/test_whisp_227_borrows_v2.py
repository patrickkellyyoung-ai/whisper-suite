"""Canonical source tests for local last-use and aliasing checks."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from whisper_lang.frontend.unified_parser import parse_module, Unary
from whisper_lang.sema.borrows_v2 import BorrowCheckerV2, check_source


def test_canonical_borrow_ast_and_live_alias_conflict():
    source = "var x = 1\nlet a = &mut x\nlet b = &x\n*a = 2\n"
    module = parse_module(source)
    assert isinstance(module.items[1].value, Unary)
    assert module.items[1].value.op == "&mut"
    errors = check_source(source)
    assert [error.code for error in errors] == ["BORROW_CONFLICT"]
    assert errors[0].span.line == 3 and errors[0].previous.line == 2


def test_sequential_last_use_shared_and_mutable_loans_pass():
    source = ("var x = 1\nlet r = &mut x\n*r = 2\n"
              "let a = &x\nlet b = &x\nprint(*a + *b)\n"
              "let next = &mut x\n*next = 4\nx = 5\n")
    assert check_source(source) == []
    assert check_source("var x = 1\nlet unused = &mut x\nlet next = &mut x\n*next = 2\n") == []


def test_shared_loan_blocks_mutation_until_actual_last_use():
    errors = check_source("var x = 1\nlet r = &x\nx = 2\nprint(*r)\n")
    assert [error.code for error in errors] == ["WRITE_CONFLICT"]
    errors = check_source("var x = 1\nlet r = &mut x\nprint(x)\n*r = 2\n")
    assert [error.code for error in errors] == ["READ_CONFLICT"]
    errors = check_source("let x = 1\nlet r = &mut x\n")
    assert errors[0].code == "IMMUTABLE_BINDING"


def test_shared_reference_write_and_copy_escape_rejected():
    assert check_source("var x = 1\nlet r = &x\n*r = 2\n")[0].code == "SHARED_WRITE"
    assert check_source("var x = 1\nlet r = &x\nlet copy = r\n")[0].code == "REFERENCE_ESCAPE"
    assert check_source("var x = 1\nlet r = &x\nconsume(r)\n")[0].code == "REFERENCE_ESCAPE"
    assert check_source("var x = 1\nlet r = &x\nlet items = [r]\n")[0].code == "REFERENCE_ESCAPE"
    assert check_source("var x = 1\nlet r = &x\nconsume([r])\n")[0].code == "REFERENCE_ESCAPE"
    assert check_source("fn bad():\n    var x = 1\n    let r = &x\n    return r\n")[0].code == "REFERENCE_ESCAPE"


def test_nested_scopes_shadowing_and_function_isolation():
    source = ("fn first() {\n var x = 1\n let r = &x\n"
              " if true { var x = 2; let inner = &mut x; *inner = 3 }\n"
              " print(*r)\n}\n"
              "fn second():\n    var x = 3\n    let r = &mut x\n    *r = 4\n")
    assert check_source(source) == []


def test_branch_and_loop_keep_outer_loans_needed_on_another_path():
    source = ("var x = 1\nlet r = &x\nif true:\n    x = 2\n"
              "else:\n    print(*r)\n")
    assert [error.code for error in check_source(source)] == ["WRITE_CONFLICT"]
    source = "var x = 1\nlet r = &x\nwhile true:\n    print(*r)\n    x = 2\n"
    assert [error.code for error in check_source(source)] == ["WRITE_CONFLICT"]


def test_loop_local_loans_expire_and_unsupported_targets_are_explicit():
    source = "var x = 1\nwhile false:\n    let r = &mut x\n    *r = 2\nx = 3\n"
    assert check_source(source) == []
    assert check_source("var x = [1]\nlet r = &x[0]\n")[0].code == "BORROW_TARGET"
    checker = BorrowCheckerV2()
    checker.check_source("var x = 1\n")
    with pytest.raises(ValueError, match="fresh"):
        checker.check_source("var y = 2\n")


def main() -> int:
    rc = pytest.main([__file__, "-q"])
    if rc == 0:
        print("WHISP227_BORROWS_V2_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
