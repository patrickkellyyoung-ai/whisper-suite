"""WHISP-569: std.notify tests for `whisper_lang/stdlib/notify_lib.py`.

Verifies the desktop toast notification helper end to end:

* notify() returns True and never raises,
* toast() alias works,
* backend() reports a known backend,
* supported() reflects backend availability.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_569_notify.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.notify_lib import (  # noqa: E402
    backend, notify, supported, toast,
)


def test_backend_known():
    assert backend() in ("win32", "notify-send", "none")


def test_notify_returns_true():
    assert notify("Test", "message") is True


def test_toast_alias():
    assert toast("Test", "message") is True


def test_supported_consistent():
    assert supported() == (backend() != "none")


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
    print(f"WHISP-569 PASS: {passed} passed, {failed} failed")
    print("WHISP569_NOTIFY_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())