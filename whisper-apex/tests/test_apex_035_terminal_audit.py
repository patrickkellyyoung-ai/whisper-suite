import hashlib
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from apex.tools.terminal_audit import TerminalAudit, TerminalAuditError
from apex.tools.terminal_runner import ControlledTerminalRunner, TerminalTimeout


def test_real_history_reopens_with_exact_commands_approvals_and_hashes(tmp_path):
    database = tmp_path / "audit.db"
    commands = [
        [sys.executable, "-c", "print('hello audit')"],
        [sys.executable, "-c", "import sys;print('out');print('failed',file=sys.stderr);sys.exit(7)"],
    ]
    completed = [subprocess.run(command, cwd=tmp_path, capture_output=True) for command in commands]
    with TerminalAudit(database) as audit:
        for index, result in enumerate(completed):
            audit.record_completed("task-main", result, workspace=tmp_path, approval_id=f"approval-{index}")
        unrelated = subprocess.run([sys.executable, "-c", "print('other task')"], capture_output=True)
        audit.record_completed("other", unrelated, workspace=tmp_path, approval_id=None)
    with TerminalAudit(database) as reader:
        history = reader.history("task-main")
        assert len(history) == 2
        assert [row["exit_code"] for row in history] == [0, 7]
        assert [row["approval_id"] for row in history] == ["approval-0", "approval-1"]
        for row, result in zip(history, completed):
            assert row["argv"] == result.args
            assert row["command"] == subprocess.list2cmdline(result.args)
            assert row["workspace"] == str(tmp_path.resolve())
            assert row["stdout_hash"] == hashlib.sha256(result.stdout).hexdigest()
            assert row["stderr_hash"] == hashlib.sha256(result.stderr).hexdigest()
            expected = hashlib.sha256(len(result.stdout).to_bytes(8, "big") + result.stdout +
                                      len(result.stderr).to_bytes(8, "big") + result.stderr).hexdigest()
            assert row["output_hash"] == expected
        assert reader.history("task-main", after_id=history[0]["id"], limit=1) == history[1:]
        print("reconstructed real task history:", [(row["exit_code"], row["approval_id"]) for row in history])


def test_runner_audits_success_nonzero_timeout_and_launch_error(tmp_path):
    with TerminalAudit(tmp_path / "audit.db") as audit:
        runner = ControlledTerminalRunner(tmp_path, audit=audit, max_output_bytes=4)
        result = runner.run([sys.executable, "-c", "print('long output')"],
                            task_id="task", approval_id="approved")
        assert result.stdout_truncated
        failed = runner.run([sys.executable, "-c", "import sys;sys.exit(3)"], task_id="task")
        assert failed.exit_code == 3
        with pytest.raises(TerminalTimeout):
            runner.run([sys.executable, "-c", "import time;print('partial',flush=True);time.sleep(10)"],
                       timeout=0.3, task_id="task", approval_id="timeout-approved")
        with pytest.raises(FileNotFoundError):
            runner.run(["nonexistent-apex-035-command"], task_id="task")
        history = audit.history("task")
        assert len(history) == 4
        assert history[0]["stdout_truncated"] is False
        assert history[0]["stdout_hash"] == hashlib.sha256(b"long output\n").hexdigest()
        assert history[0]["stdout_bytes"] > len(result.stdout.encode())
        assert history[1]["exit_code"] == 3
        assert history[2]["timed_out"] is True and history[2]["exit_code"] is None
        assert history[2]["approval_id"] == "timeout-approved"
        assert history[2]["stdout_bytes"] > 0
        assert "FileNotFoundError" in history[3]["error"]


def test_concurrent_real_processes_persist_without_lost_rows(tmp_path):
    with TerminalAudit(tmp_path / "audit.db") as first, TerminalAudit(tmp_path / "audit.db") as second:
        def execute(index):
            result = subprocess.run([sys.executable, "-c", f"print({index})"], capture_output=True, cwd=tmp_path)
            return (first if index % 2 else second).record_completed(
                "parallel", result, workspace=tmp_path, approval_id=f"permit-{index}")

        with ThreadPoolExecutor(max_workers=4) as pool:
            ids = list(pool.map(execute, range(12)))
        history = first.history("parallel")
        assert len(history) == len(set(ids)) == 12
        assert {row["approval_id"] for row in history} == {f"permit-{i}" for i in range(12)}
        assert all(row["exit_code"] == 0 for row in history)


def test_invalid_context_prevents_execution_and_history_is_append_only(tmp_path):
    marker = tmp_path / "must-not-exist"
    with TerminalAudit(tmp_path / "audit.db") as audit:
        runner = ControlledTerminalRunner(tmp_path, audit=audit)
        with pytest.raises(TerminalAuditError):
            runner.run([sys.executable, "-c", f"open({str(marker)!r},'w').write('bad')"])
        assert not marker.exists()
        assert audit.history("task") == []
        runner.run([sys.executable, "-c", "print('retained')"], task_id="task")
        with sqlite3.connect(audit.db_path) as connection:
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                connection.execute("DELETE FROM terminal_commands")
            with pytest.raises(sqlite3.IntegrityError, match="append-only"):
                connection.execute("UPDATE terminal_commands SET exit_code=0")
        assert len(audit.history("task")) == 1
    closed_runner = ControlledTerminalRunner(tmp_path, audit=audit)
    with pytest.raises(TerminalAuditError, match="closed"):
        closed_runner.run([sys.executable, "-c", f"open({str(marker)!r},'w').write('bad')"], task_id="task")
    assert not marker.exists()


def test_output_hash_distinguishes_real_stdout_stderr_boundaries(tmp_path):
    with TerminalAudit(tmp_path / "audit.db") as audit:
        for stdout, stderr in (("ab", "c"), ("a", "bc")):
            result = subprocess.run(
                [sys.executable, "-c", f"import sys;sys.stdout.write({stdout!r});sys.stderr.write({stderr!r})"],
                capture_output=True, cwd=tmp_path,
            )
            assert result.stdout + result.stderr == b"abc"
            audit.record_completed("streams", result, workspace=tmp_path, approval_id=None)
        history = audit.history("streams")
        assert history[0]["output_hash"] != history[1]["output_hash"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-s"]))
