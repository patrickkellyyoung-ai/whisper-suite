"""Tests for WHISP-034 (whisper_lang/sema/mutability.py)."""

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.sema.mutability import MutabilityChecker


def test_mutability_checker() -> None:
    checker = MutabilityChecker()
    src = (
        "let x = 10\n"
        "var y = 20\n"
        "y = 25\n"
        "y += 5\n"
        "x = 99\n"
    )
    errors = checker.check_source(src)
    assert len(errors) == 1
    assert errors[0].name == "x"
    assert errors[0].line == 5
    assert "immutable" in str(errors[0]).lower()


if __name__ == "__main__":
    test_mutability_checker()
    print("WHISP-034 PASS: mutability.py rejected immutable reassignment cleanly")