import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.assert_lib import (
    WhisperAssertionError,
    assert_eq,
    assert_err,
    assert_ne,
    assert_ok,
    assert_true,
)


def test_assert_lib():
    assert_eq(2 + 2, 4)
    assert_ne(1, 2)
    assert_true(True)
    assert assert_ok({"ok": True, "value": 99}) == 99
    assert assert_err({"ok": False, "error": "boom"}) == "boom"

    try:
        assert_eq(1, 2, "math check")
        assert False, "Expected WhisperAssertionError"
    except WhisperAssertionError as exc:
        assert "math check" in str(exc)
        assert "expected 2, got 1" in str(exc)


if __name__ == "__main__":
    test_assert_lib()
    print("WHISP-094_PASS")
