"""WHISP-203: Tests for strict `let` immutability & `var` mutability checker."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.mutability_v2 import assert_mutable_safe, check_mutability


def test_let_reassignment_rejected_with_suggestion() -> None:
    src = (
        "let x = 10\n"
        "x = 20\n"
    )
    errs = check_mutability(src)
    assert len(errs) == 1, errs
    assert errs[0].name == "x"
    assert errs[0].line == 2
    assert "immutable 'let' binding 'x'" in errs[0].message
    assert "var x" in errs[0].suggestion


def test_let_compound_assignment_rejected() -> None:
    src = (
        "let count = 0\n"
        "count += 1\n"
    )
    errs = check_mutability(src)
    assert len(errs) == 1, errs
    assert errs[0].name == "count"


def test_var_updates_allowed() -> None:
    src = (
        "var total = 0\n"
        "total = 10\n"
        "total += 5\n"
        "total -= 2\n"
    )
    assert check_mutability(src) == []
    assert_mutable_safe(src)


def test_equality_comparison_not_treated_as_assignment() -> None:
    src = (
        "let x = 5\n"
        "let ok = x == 5\n"
    )
    assert check_mutability(src) == []


def main() -> int:
    test_let_reassignment_rejected_with_suggestion()
    test_let_compound_assignment_rejected()
    test_var_updates_allowed()
    test_equality_comparison_not_treated_as_assignment()
    print("WHISP-203 PASS: let immutability and var mutability enforced")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
