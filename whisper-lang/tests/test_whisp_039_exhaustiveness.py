"""WHISP-039: missing enum variants and unreachable match arms are reported."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.sema.exhaustiveness import ExhaustError, check_match


def test_missing_enum_variant_is_reported():
    report = check_match(["Red", "Green", "Blue"], ["Red", "Green"])
    assert report.ok is False
    assert report.missing == ["Blue"]
    assert report.unreachable == []
    none = check_match(["Ok", "Err"], [])
    assert none.missing == ["Ok", "Err"]


def test_full_cover_or_pattern_and_wildcard_are_exhaustive():
    assert check_match(["Red", "Green", "Blue"], ["Blue", "Red", "Green"]).ok is True
    assert check_match(["Red", "Green", "Blue"], [("Red", "Green"), "Blue"]).ok is True
    wild = check_match(["Red", "Green", "Blue"], ["_"])
    assert wild.ok is True
    assert wild.missing == []


def test_unreachable_arms_after_duplicate_or_wildcard():
    dup = check_match(["Red", "Green"], ["Red", "Red", "Green"])
    assert dup.missing == []
    assert dup.unreachable == [1]
    late = check_match(["Red", "Green", "Blue"], ["Red", "_", "Blue"])
    assert late.missing == []
    assert late.unreachable == [2]
    assert late.ok is False


def test_unknown_variant_and_empty_enum_fail():
    try:
        check_match(["Red"], ["Yellow"])
        raise AssertionError("an unknown variant must fail")
    except ExhaustError as exc:
        assert "Yellow" in str(exc)
    try:
        check_match([], ["_"])
        raise AssertionError("an empty variant list must fail")
    except ExhaustError as exc:
        assert "empty" in str(exc)
    try:
        check_match(["Red", "Red"], ["Red"])
        raise AssertionError("a duplicate variant declaration must fail")
    except ExhaustError as exc:
        assert "duplicate" in str(exc)
