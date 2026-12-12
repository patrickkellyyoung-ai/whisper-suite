"""APEX-034 acceptance tests: execution timeout & output limiter.

Acceptance: "pytest tests/test_apex_034_exec_limits.py terminates a runaway sleep/loop cleanly."
Every test runs REAL subprocesses (this interpreter / the platform shell); liveness is checked with psutil.
"""
import os
import subprocess
import sys
import textwrap
import threading
import time

import psutil
import pytest

from apex.contracts import ApexError, ToolResult
from apex.tools.exec_limits import ExecLimits, ExecResult, kill_process_tree, main, run_limited

PY = sys.executable


def py(code: str) -> list:
    return [PY, "-c", textwrap.dedent(code)]


def dead(pid: int) -> bool:
    if not psutil.pid_exists(pid):
        return True
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def wait_dead(pid: int, within: float = 5.0) -> bool:
    end = time.monotonic() + within
    while time.monotonic() < end:
        if dead(pid):
            return True
        time.sleep(0.05)
    return dead(pid)


# ---------------------------------------------------------------- timeouts
def test_runaway_cpu_loop_is_terminated_at_the_timeout():
    r = run_limited(py("while True: pass"), limits=ExecLimits(timeout_s=1.0))
    assert r.timed_out and r.finish_reason == "timeout" and not r.ok
    assert 0.9 <= r.duration_s < 5.0
    assert r.killed and r.returncode != 0
    assert wait_dead(r.pid)


def test_long_sleep_is_terminated_cleanly():
    t0 = time.monotonic()
    r = run_limited(py("import time; time.sleep(120)"), limits=ExecLimits(timeout_s=1.0))
    assert r.timed_out and time.monotonic() - t0 < 6
    assert wait_dead(r.pid)


def test_command_that_finishes_before_the_timeout_is_untouched():
    r = run_limited(py("print('done')"), limits=ExecLimits(timeout_s=20))
    assert r.ok and r.finish_reason == "exit" and r.returncode == 0 and not r.killed
    assert r.stdout.strip() == "done" and r.duration_s < 10


def test_nonzero_exit_is_reported_not_raised():
    r = run_limited(py("import sys; sys.stderr.write('bad'); sys.exit(7)"))
    assert (r.returncode, r.finish_reason, r.ok) == (7, "exit", False)
    assert r.stderr == "bad"


def test_whole_process_tree_dies_not_just_the_parent(tmp_path):
    pidfile = tmp_path / "grandchild.pid"
    code = f"""
        import subprocess, sys, time
        child = subprocess.Popen([{PY!r}, '-c', 'import time; time.sleep(300)'])
        open({str(pidfile)!r}, 'w').write(str(child.pid))
        time.sleep(300)
    """
    r = run_limited(py(code), limits=ExecLimits(timeout_s=2.5))
    assert r.timed_out
    grandchild = int(pidfile.read_text())
    assert wait_dead(r.pid) and wait_dead(grandchild), "grandchild survived the timeout"


def test_shell_string_command_with_runaway_child_is_stopped():
    cmd = f'"{PY}" -c "import time; time.sleep(120)"'
    t0 = time.monotonic()
    r = run_limited(cmd, limits=ExecLimits(timeout_s=1.0))
    assert r.timed_out
    assert time.monotonic() - t0 < 5, "the shell's child kept the pipes open: tree was not killed"


# ---------------------------------------------------------------- output caps
def test_output_flood_is_cut_off_at_the_cap_and_killed():
    t0 = time.monotonic()
    r = run_limited(py("while True: print('x' * 1000)"), limits=ExecLimits(timeout_s=30, max_stdout_bytes=10_000))
    assert r.output_limited and r.finish_reason == "output_limit" and r.killed
    assert r.stdout_bytes == 10_000 == len(r.stdout.encode()) and r.stdout_truncated
    assert time.monotonic() - t0 < 15
    assert wait_dead(r.pid)


def test_truncation_without_kill_counts_every_dropped_byte_exactly():
    # raw bytes: text-mode stdout would turn each \n into \r\n on Windows and change the count
    code = "import sys; sys.stdout.buffer.write((b'a' * 999 + b'\\n') * 1000)"      # exactly 1,000,000 bytes
    r = run_limited(py(code), limits=ExecLimits(timeout_s=30, max_stdout_bytes=1000, kill_on_output_limit=False))
    assert r.ok and r.finish_reason == "exit" and not r.killed
    assert r.stdout_bytes == 1000 and r.stdout_dropped == 999_000
    assert "truncated" in r.render() and "999000" in r.render()


def test_a_flooding_child_never_deadlocks_on_a_full_pipe():
    code = "import sys; sys.stdout.write('z' * 20_000_000)"
    t0 = time.monotonic()
    r = run_limited(py(code), limits=ExecLimits(timeout_s=60, max_stdout_bytes=1000, kill_on_output_limit=False))
    assert r.ok and r.stdout_dropped == 20_000_000 - 1000
    assert time.monotonic() - t0 < 40


def test_stdout_and_stderr_are_capped_independently():
    code = "import sys; sys.stdout.write('o' * 100); sys.stderr.write('e' * 5000)"
    r = run_limited(py(code), limits=ExecLimits(timeout_s=30, max_stdout_bytes=1000, max_stderr_bytes=1000,
                                                kill_on_output_limit=False))
    assert (r.stdout_bytes, r.stdout_dropped) == (100, 0)
    assert (r.stderr_bytes, r.stderr_dropped) == (1000, 4000)
    assert r.stderr_truncated and not r.stdout_truncated


def test_stderr_flood_alone_also_triggers_the_kill():
    r = run_limited(py("import sys\nwhile True: sys.stderr.write('E' * 1000)"),
                    limits=ExecLimits(timeout_s=30, max_stderr_bytes=2000))
    assert r.output_limited and r.stderr_bytes == 2000 and wait_dead(r.pid)


def test_zero_cap_kills_on_the_first_byte():
    r = run_limited(py("import time; print('hi', flush=True); time.sleep(60)"),
                    limits=ExecLimits(timeout_s=30, max_stdout_bytes=0))
    assert r.output_limited and r.stdout == "" and r.stdout_dropped >= 3


def test_output_exactly_at_the_cap_is_not_truncated():
    r = run_limited(py("import sys; sys.stdout.write('q' * 500)"), limits=ExecLimits(max_stdout_bytes=500))
    assert r.ok and r.stdout == "q" * 500 and r.stdout_dropped == 0 and not r.stdout_truncated


# ---------------------------------------------------------------- text handling
def test_cap_never_leaves_half_a_utf8_character():
    r = run_limited(py("import sys; sys.stdout.buffer.write('\\u20ac'.encode() * 100)"),
                    limits=ExecLimits(max_stdout_bytes=100, kill_on_output_limit=False))
    assert r.stdout_bytes == 100 and r.stdout == "€" * 33 and "�" not in r.stdout


def test_invalid_utf8_in_the_middle_is_replaced_not_fatal():
    r = run_limited(py("import sys; sys.stdout.buffer.write(b'a\\xffb')"))
    assert r.ok and r.stdout == "a�b"


def test_stdin_text_reaches_the_child_and_missing_stdin_is_eof_not_a_hang():
    r = run_limited(py("import sys; print(sys.stdin.read().upper())"), stdin_text="hello")
    assert r.stdout.strip() == "HELLO"
    r2 = run_limited(py("import sys; print(len(sys.stdin.read()))"), limits=ExecLimits(timeout_s=10))
    assert r2.ok and r2.stdout.strip() == "0"


def test_cwd_and_env_are_applied(tmp_path):
    env = dict(os.environ, APEX_TEST_VALUE="v-123")
    r = run_limited(py("import os; print(os.getcwd()); print(os.environ['APEX_TEST_VALUE'])"), cwd=str(tmp_path), env=env)
    lines = r.stdout.split()
    assert os.path.samefile(lines[0], tmp_path) and lines[1] == "v-123"


# ---------------------------------------------------------------- rendering & contract
def test_render_and_toolresult_mapping():
    to = run_limited(py("import time; time.sleep(60)"), limits=ExecLimits(timeout_s=0.5))
    assert "wall-clock timeout" in to.render()
    tr = to.to_tool_result("call-1", "terminal")
    assert isinstance(tr, ToolResult) and not tr.ok and tr.error == "timeout"
    assert tr.metadata["finish_reason"] == "timeout" and tr.metadata["killed"] is True and tr.duration_ms >= 400

    flood = run_limited(py("while True: print('x'*500)"), limits=ExecLimits(max_stdout_bytes=1000))
    assert flood.to_tool_result("c2").error == "output_limit" and "output limit exceeded" in flood.render()

    bad = run_limited(py("import sys; sys.exit(3)"))
    assert bad.to_tool_result("c3").error == "exit code 3"
    good = run_limited(py("print('fine')"))
    tr = good.to_tool_result("c4")
    assert tr.ok and tr.error is None and tr.output.strip() == "fine" and tr.tool_call_id == "c4"


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("kwargs", [
    {"timeout_s": 0}, {"timeout_s": -1}, {"timeout_s": float("inf")}, {"timeout_s": True}, {"timeout_s": "5"},
    {"max_stdout_bytes": -1}, {"max_stderr_bytes": 1.5}, {"max_stdout_bytes": True}, {"grace_s": -0.1},
    {"kill_on_output_limit": "yes"},
])
def test_invalid_limits_are_rejected(kwargs):
    with pytest.raises(ApexError) as ei:
        ExecLimits(**kwargs)
    assert ei.value.code == "EXEC_LIMITS_INVALID"


def test_unstartable_and_empty_commands_raise_apexerror():
    with pytest.raises(ApexError) as ei:
        run_limited(["definitely-not-a-real-binary-apex034"])
    assert ei.value.code == "EXEC_START_FAILED"
    for empty in ("", "   ", [], [""]):
        with pytest.raises(ApexError) as ei:
            run_limited(empty)
        assert ei.value.code == "EXEC_EMPTY_COMMAND"


# ---------------------------------------------------------------- concurrency & hygiene
def test_parallel_runs_are_independent_and_leak_no_threads():
    before = threading.active_count()
    results: dict = {}

    def work(i):
        if i % 2:
            results[i] = run_limited(py("import time; time.sleep(60)"), limits=ExecLimits(timeout_s=1.0))
        else:
            results[i] = run_limited(py(f"print({i})"), limits=ExecLimits(timeout_s=20))
    t0 = time.monotonic()
    ts = [threading.Thread(target=work, args=(i,)) for i in range(6)]
    [t.start() for t in ts]; [t.join(60) for t in ts]
    assert time.monotonic() - t0 < 20
    for i, r in results.items():
        assert r.timed_out if i % 2 else (r.ok and r.stdout.strip() == str(i))
    assert all(wait_dead(r.pid) for r in results.values())
    deadline = time.monotonic() + 5
    while threading.active_count() > before and time.monotonic() < deadline:
        time.sleep(0.05)
    assert threading.active_count() <= before, "reader threads leaked"


def test_kill_process_tree_helper_on_an_already_finished_process():
    p = subprocess.Popen(py("pass"))
    p.wait()
    assert kill_process_tree(p) is False


def test_cli_entry_point(capsys):
    assert main(["--timeout", "10", "--", PY, "-c", "print('cli-ok')"]) == 0
    assert "cli-ok" in capsys.readouterr().out
    assert main(["--timeout", "10", "--", PY, "-c", "import sys; sys.exit(2)"]) == 1


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-p", "no:cacheprovider"])
    if rc == 0:
        print("APEX-034 PASS: exec limits terminate runaway sleep/loop/flood cleanly")
    raise SystemExit(rc)
