"""WHISP-574: std.shell tests for `whisper_lang/stdlib/shell_lib.py`.

Verifies the safe shell runner end to end:

* run() executes argv lists (no shell) and captures output,
* run_shell() runs allowed commands and refuses disallowed ones,
* allowlist management (allow/deny/is_allowed),
* timeout handling.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_574_shell.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.shell_lib import (  # noqa: E402
    DEFAULT_ALLOWED, allow, deny, is_allowed, run, run_shell,
)


def test_run_captures_stdout():
    r = run([sys.executable, "-c", "print('hi')"])
    assert r.ok and r.stdout.strip() == "hi"


def test_run_captures_exit_code():
    r = run([sys.executable, "-c", "import sys; sys.exit(3)"])
    assert not r.ok and r.exit_code == 3


def test_run_shell_allowed():
    r = run_shell("echo safe")
    assert r.ok
    assert "safe" in r.stdout


def test_run_shell_disallowed_refused():
    r = run_shell("rm -rf /")
    assert not r.ok
    assert "not allowed" in r.stderr


def test_is_allowed():
    assert is_allowed("echo hi")
    assert is_allowed("pwd")
    assert not is_allowed("rm -rf /")
    assert not is_allowed("format c:")


def test_allow_deny_management():
    assert not is_allowed("git status")
    allow("git")
    assert is_allowed("git status")
    deny("git")
    assert not is_allowed("git status")


def test_default_allowlist():
    assert "echo" in DEFAULT_ALLOWED
    assert "ls" in DEFAULT_ALLOWED or "dir" in DEFAULT_ALLOWED


def test_run_timeout():
    r = run([sys.executable, "-u", "-c", "import time; time.sleep(30)"], timeout=0.5)
    assert r.timed_out and r.exit_code is None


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
    print(f"WHISP-574 PASS: {passed} passed, {failed} failed")
    print("WHISP574_SHELL_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())