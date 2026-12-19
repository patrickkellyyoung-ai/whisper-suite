"""Tests for WHISP-038 (whisper_lang/sema/unions.py)."""

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.sema.unions import TaggedUnion, UnionNarrowingChecker, UnionTypeError


def test_union_narrowing_checker() -> None:
    checker = UnionNarrowingChecker()
    val_union = TaggedUnion("Value", {"Int": "i64", "Str": "str"})

    # Un-narrowed access must be rejected
    try:
        checker.require_narrowed("v", val_union, "Int", narrowed_to=None)
        raise AssertionError("Expected UnionTypeError for un-narrowed union")
    except UnionTypeError as exc:
        assert "un-narrowed" in str(exc)

    # Narrowed access in match branch succeeds
    ty = checker.require_narrowed("v", val_union, "Int", narrowed_to="Int")
    assert ty == "i64"


if __name__ == "__main__":
    test_union_narrowing_checker()
    print("WHISP-038 PASS: unions.py rejected un-narrowed union and allowed narrowed branch")