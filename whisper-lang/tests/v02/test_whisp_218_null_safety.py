"""WHISP-218: Tests for optional chaining `?.`, null-coalescing `??` & safe index `?[]`."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.null_safety import eval_optional_chain, null_coalesce, safe_getattr, safe_index


def test_deep_null_chains_and_fallback() -> None:
    user = SimpleNamespace(profile=SimpleNamespace(name="Anita", tags=["dev", "ai"]))
    assert eval_optional_chain(user, [("attr", "profile"), ("attr", "name")], "anon") == "Anita"
    assert eval_optional_chain(user, [("attr", "profile"), ("attr", "tags"), ("index", 1)], "none") == "ai"
    assert eval_optional_chain(user, [("attr", "profile"), ("attr", "tags"), ("index", 99)], "none") == "none"

    missing = SimpleNamespace(profile=None)
    assert eval_optional_chain(missing, [("attr", "profile"), ("attr", "name")], "anon") == "anon"
    assert eval_optional_chain(None, [("attr", "a"), ("attr", "b")], 42) == 42


def test_null_coalesce_preserves_falsy_non_none() -> None:
    assert null_coalesce(0, 10) == 0
    assert null_coalesce("", "default") == ""
    assert null_coalesce(False, True) is False
    assert null_coalesce(None, "fallback") == "fallback"


def test_safe_index_and_getattr_no_crash() -> None:
    assert safe_getattr(None, "x") is None
    assert safe_index([10, 20], 5) is None
    assert safe_index({"a": 1}, "b") is None
    assert safe_index(None, 0) is None


def main() -> int:
    test_deep_null_chains_and_fallback()
    test_null_coalesce_preserves_falsy_non_none()
    test_safe_index_and_getattr_no_crash()
    print("WHISP-218 PASS: optional chaining, null-coalescing & safe indexing verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
