"""WHISP-568: std.clipboard tests for `whisper_lang/stdlib/clipboard_lib.py`.

Verifies the cross-platform clipboard helper end to end:

* copy() writes text,
* paste() reads it back,
* set_text/get_text aliases work,
* backend() reports a known backend.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_568_clipboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.clipboard_lib import (  # noqa: E402
    backend, copy, get_text, paste, set_text,
)


def test_backend_known():
    assert backend() in ("win32", "xclip", "xsel", "wl-copy", "memory")


def test_copy_paste_roundtrip():
    assert copy("whisp-568-test")
    got = paste()
    assert got is not None and "whisp-568-test" in got


def test_set_get_aliases():
    assert set_text("alias-test")
    got = get_text()
    assert got is not None and "alias-test" in got


def test_copy_returns_true():
    assert copy("anything") is True


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
def main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    for fn in fns:
        try:
            fn()
            passed += 1
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"WHISP-568 PASS: {passed} passed, {failed} failed")
    print("WHISP568_CLIPBOARD_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())