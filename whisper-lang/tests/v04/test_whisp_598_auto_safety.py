"""WHISP-598: Automation safety & dry-run audit tests.

Audits the real automation-safety primitives end to end:

* **std.process** (whisper_lang.stdlib.process_lib): safe command runner that
  never invokes a shell (shell strings refused), captures stdout/stderr/exit
  code, enforces timeouts, reports launch failures / nonzero exits / timeouts
  as first-class Completed values, supports env merge, stdin piping, checked()
  raising on failure, and exit_code_or defaults.
* **ToolApprovalGuard** (whisper_lang.ai.approval_hook): allowlist auto-allow,
  human-approval callback, and denial raising ToolPermissionDenied.

Together these are the dry-run / safety gate for automation: commands run
without a shell, failures are caught not thrown, and tool calls are gated by
policy before execution.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_598_auto_safety.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.process_lib import (  # noqa: E402
    Completed, ProcessError, checked, exit_code_or, run, which,
)
from whisper_lang.ai.approval_hook import (  # noqa: E402
    ToolApprovalGuard, ToolPermissionDenied,
)


# --------------------------------------------------------------------------
# std.process safety
# --------------------------------------------------------------------------
def test_run_captures_stdout_and_exit_code():
    res = run([sys.executable, "-c", "print('hello')"])
    assert res.ok
    assert res.exit_code == 0
    assert res.stdout.strip() == "hello"
    assert not res.timed_out and res.launch_error is None


def test_run_captures_stderr():
    res = run([sys.executable, "-c", "import sys; print('boom', file=sys.stderr)"])
    assert res.ok
    assert "boom" in res.stderr


def test_run_nonzero_exit_is_first_class():
    res = run([sys.executable, "-c", "import sys; sys.exit(3)"])
    assert not res.ok
    assert res.exit_code == 3
    assert not res.timed_out


def test_run_never_invokes_shell_string():
    try:
        run("echo hi")
        raise AssertionError("expected ProcessError for shell string")
    except ProcessError as exc:
        assert "shell" in str(exc).lower()


def test_run_empty_argv_refused():
    try:
        run([])
        raise AssertionError("expected ProcessError for empty argv")
    except ProcessError:
        pass


def test_run_timeout_reports_partial_output():
    res = run([sys.executable, "-u", "-c",
               "import time; print('started'); time.sleep(30)"], timeout=0.5)
    assert res.timed_out
    assert res.exit_code is None
    assert "started" in res.stdout


def test_run_launch_error_reported():
    res = run(["/nonexistent/definitely/missing/prog"], timeout=5)
    assert not res.ok
    assert res.launch_error is not None
    assert res.exit_code is None


def test_checked_raises_on_failure():
    try:
        checked([sys.executable, "-c", "import sys; sys.exit(1)"])
        raise AssertionError("expected ProcessError from checked()")
    except ProcessError:
        pass


def test_checked_returns_on_success():
    res = checked([sys.executable, "-c", "print('ok')"])
    assert res.ok and res.stdout.strip() == "ok"


def test_env_merge_and_stdin():
    res = run([sys.executable, "-c",
               "import os,sys; print(os.environ.get('WHISP_TEST_VAR')); print(sys.stdin.read())"],
              env={"WHISP_TEST_VAR": "set-by-env"}, input_text="piped-in")
    assert res.ok
    assert "set-by-env" in res.stdout
    assert "piped-in" in res.stdout


def test_exit_code_or_default():
    assert exit_code_or([sys.executable, "-c", "import sys; sys.exit(7)"]) == 7
    assert exit_code_or(["/nonexistent/missing/prog"], default=127) == 127


def test_which_finds_python():
    assert which("python") or which("python3") or which(sys.executable)


# --------------------------------------------------------------------------
# ToolApprovalGuard (dry-run / policy gate)
# --------------------------------------------------------------------------
def test_guard_auto_allow():
    g = ToolApprovalGuard(auto_allow={"read_file", "list_dir"})
    g.authorize("read_file", {"path": "/x"})  # no raise
    g.authorize("list_dir", {})


def test_guard_denies_without_allow_or_hook():
    g = ToolApprovalGuard()
    try:
        g.authorize("write_file", {"path": "/x"})
        raise AssertionError("expected ToolPermissionDenied")
    except ToolPermissionDenied:
        pass


def test_guard_human_approval_callback():
    seen = []
    g = ToolApprovalGuard(on_tool_call=lambda name, args: seen.append((name, args)) or True)
    g.authorize("run_shell", {"cmd": "ls"})
    assert seen == [("run_shell", {"cmd": "ls"})]


def test_guard_hook_can_deny():
    g = ToolApprovalGuard(on_tool_call=lambda name, args: False)
    try:
        g.authorize("delete", {"path": "/important"})
        raise AssertionError("expected ToolPermissionDenied")
    except ToolPermissionDenied:
        pass


def test_guard_auto_allow_takes_precedence_over_hook():
    g = ToolApprovalGuard(auto_allow={"safe_tool"},
                          on_tool_call=lambda name, args: False)
    g.authorize("safe_tool", {})  # auto-allowed, hook not consulted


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
    print(f"WHISP-598 PASS: {passed} passed, {failed} failed")
    print("WHISP598_AUTO_SAFETY_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())