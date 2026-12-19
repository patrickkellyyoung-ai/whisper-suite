"""WHISP-036: Test trait definition & implementation checker."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.traits import MethodSig, TraitChecker, TraitError


def test_trait_checker() -> None:
    tc = TraitChecker()
    tc.define_trait(
        "Display",
        [MethodSig("fmt", ("self",), "str")],
    )

    # Valid impl
    tc.check_impl("Display", "Person", [MethodSig("fmt", ("self",), "str")])

    # Missing method
    try:
        tc.check_impl("Display", "Empty", [])
        raise AssertionError("Expected TraitError for missing method")
    except TraitError:
        pass

    # Signature mismatch
    try:
        tc.check_impl("Display", "Bad", [MethodSig("fmt", ("self",), "int")])
        raise AssertionError("Expected TraitError for signature mismatch")
    except TraitError:
        pass


if __name__ == "__main__":
    test_trait_checker()
    print("WHISP-036 PASS: TraitChecker validated required methods and signatures.")
