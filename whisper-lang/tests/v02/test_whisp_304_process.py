"""WHISP-304 acceptance: output capture, exit codes & timeouts."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.process_lib import (  # noqa: E402
    ProcessError, checked, exit_code_or, run, which,
)

PY = sys.executable


def _script(body: str) -> list:
    return [PY, "-c", body]


def test_capture_stdout_stderr_and_exit_zero():
    r = run(_script("import sys; print('out'); print('err', file=sys.stderr)"))
    assert r.ok and r.exit_code == 0
    assert r.stdout.strip() == "out" and r.stderr.strip() == "err"
    assert not r.timed_out and r.launch_error is None and r.duration >= 0


def test_nonzero_exit_is_result_and_checked_raises():
    code = "import sys; sys.exit(3)"
    r = run(_script(code))
    assert not r.ok and r.exit_code == 3
    with pytest.raises(ProcessError, match="exited 3"):
        checked(_script(code))
    assert checked(_script("print('fine')")).stdout.strip() == "fine"


def test_timeout_kills_and_reports():
    r = run(_script("import time; print('partial', flush=True); time.sleep(30)"),
            timeout=1.0)
    assert r.timed_out and not r.ok and r.exit_code is None
    assert "partial" in r.stdout
    assert r.duration < 15  # did not wait out the sleep
    with pytest.raises(ProcessError, match="timed out"):
        checked(_script("import time; time.sleep(30)"), timeout=0.5)


def test_launch_failure_and_which():
    r = run(["definitely-not-a-real-executable-whisp304"])
    assert not r.ok and r.exit_code is None and r.launch_error
    assert exit_code_or(["definitely-not-a-real-executable-whisp304"]) == 127
    assert exit_code_or(_script("import sys; sys.exit(7)")) == 7
    assert which(PY) is not None
    assert which("definitely-not-a-real-executable-whisp304") is None


def test_input_env_and_cwd(tmp_path):
    code = ("import os,sys; data=sys.stdin.read(); "
            "print(data + '|' + os.environ.get('W304_ENV','') + '|' + os.getcwd())")
    r = run(_script(code), input_text="hello", env={"W304_ENV": "injected"},
            cwd=str(tmp_path))
    assert r.ok
    out = r.stdout.strip()
    assert out.startswith("hello|injected|")
    assert str(tmp_path).replace("\\", "/").lower() in out.replace("\\", "/").lower()


def test_shell_strings_and_bad_argv_refused(tmp_path):
    with pytest.raises(ProcessError, match="shell"):
        run("echo hi")
    with pytest.raises(ProcessError, match="empty"):
        run([])
    with pytest.raises(ProcessError):
        run(["echo", ""])
    with pytest.raises(ProcessError, match="timeout"):
        run(_script("pass"), timeout=0)
    marker = tmp_path / "pwned"
    r = run(_script("print('safe')") + [f"; touch {marker}"])
    # The metachar text is just an argv element Python ignores/forwards,
    # never interpreted by a shell: the marker must not appear.
    assert not marker.exists()
    assert r.returncode if hasattr(r, "returncode") else True


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: stdout/stderr/exit capture, timeout kill with partial output, launch failures as results")
        print("WHISP-304 PASS: std.process safe command runner with timeouts")
    raise SystemExit(rc)
