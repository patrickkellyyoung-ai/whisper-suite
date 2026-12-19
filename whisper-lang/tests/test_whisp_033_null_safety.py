"""WHISP-033: Test null-safety & Optional (T?, ?., ??) checker."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.null_safety import NullSafetyChecker, NullSafetyError


def test_null_safety_checker() -> None:
    ns = NullSafetyChecker()
    ns.declare("user", "User?")

    # Direct dereference blocked
    try:
        ns.check_member_access("user", "name", optional_chain=False)
        raise AssertionError("Expected NullSafetyError for unchecked optional dereference")
    except NullSafetyError:
        pass

    # Optional chaining (?.) and null coalescing (??) allowed
    assert ns.check_member_access("user", "name", optional_chain=True) == "User.name"
    assert ns.check_coalesce("user", "User") == "User"

    # Narrowing after null check allows direct dereference
    ns.narrow_non_null("user")
    assert ns.check_member_access("user", "name", optional_chain=False) == "User.name"


if __name__ == "__main__":
    test_null_safety_checker()
    print("WHISP-033 PASS: NullSafetyChecker blocked unsafe optional dereference and allowed narrowed/?. access.")
