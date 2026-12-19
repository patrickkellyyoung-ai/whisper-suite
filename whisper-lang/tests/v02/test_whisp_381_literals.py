"""WHISP-381: Literal decode & malformed-escape rejection QA.

QA integration test for WHISP-008: decode literals and reject malformed escapes.
"""

from __future__ import annotations

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.frontend.literals import LiteralError, tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_decodes_valid_literals() -> None:
    src = '42 0xFF 0b1010 1.5 2e-1 true false null "a\\n\\u0041" "hi {name}!"'
    kinds = [(tok.kind, tok.value) for tok in tokenize(src)]
    assert kinds[0] == ("int", 42)
    assert kinds[1] == ("int", 255)
    assert kinds[2] == ("int", 10)
    assert kinds[3] == ("float", 1.5)
    assert kinds[4] == ("float", 0.2)
    assert kinds[5] == ("bool", True)
    assert kinds[6] == ("bool", False)
    assert kinds[7] == ("null", None)
    assert kinds[8] == ("string", "a\nA")
    assert kinds[9] == ("interp", [{"text": "hi "}, {"expr": "name"}, {"text": "!"}])


def test_rejects_malformed_escapes() -> None:
    for src in ('"\\q"', '"\\u12"', '"unterminated', "0x", "0b102", '"{'):
        try:
            tokenize(src)
        except LiteralError:
            continue
        raise AssertionError(f"expected LiteralError for {src!r}")


def main() -> int:
    import pytest
    rc = pytest.main([__file__, "-q"])
    if rc != 0:
        print("FAIL literals")
        return int(rc) or 1
    print("PASS literals=2")
    print("WHISP_008_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())