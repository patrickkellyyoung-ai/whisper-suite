"""Release queue dependencies only with independently executed verification.

Use this engine's queue for enqueue/claim operations. Bare PersistentTaskQueue
instances retain their original completion-only behavior. Verifier identities
and commands must be supplied by trusted orchestration, not task owners.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from apex.contracts import ApexError, utc_now
from apex.planning.task_queue import PersistentTaskQueue, Task
from apex.tools.fs_read import workspace_root


class DependencyError(ApexError):
    def __init__(self, code: str, message: str):
        super().__init__(code, message)


def _fingerprint(task: Task) -> str:
    data = json.dumps(task.to_dict(), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Verification:
    task_id: str
    verifier: str
    passed: bool
    returncode: int | None
    output: str
    reason: str


class DependencyReleaseEngine:
    def __init__(self, db_path: str | Path, workspace: str | Path):
        self.workspace = workspace_root(workspace)
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._con = sqlite3.connect(path, check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        with self._con:
            self._con.execute("""
                CREATE TABLE IF NOT EXISTS dependency_verifications (
                    task_id TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,
                    verifier TEXT NOT NULL, passed INTEGER NOT NULL,
                    returncode INTEGER, command_json TEXT NOT NULL,
                    output TEXT NOT NULL, output_sha256 TEXT NOT NULL,
                    token TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL
                )
            """)
        self.queue = PersistentTaskQueue(path, prerequisite_checker=self.is_verified)

    def close(self) -> None:
        self.queue.close()
        with self._lock:
            self._con.close()

    def __enter__(self) -> DependencyReleaseEngine:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def is_verified(self, task: Task) -> bool:
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM dependency_verifications WHERE task_id=?", (task.task_id,)
            ).fetchone()
        return bool(
            row is not None and task.status == "completed" and row["passed"] == 1
            and row["returncode"] == 0 and row["fingerprint"] == _fingerprint(task)
            and row["verifier"] != task.owner and row["token"] in row["output"].splitlines()
            and row["output_sha256"] == hashlib.sha256(row["output"].encode()).hexdigest()
        )

    def verify(self, task_id: str, *, verifier: str, command: Sequence[str],
               token: str, timeout: float = 30) -> Verification:
        task = self.queue.get_task(task_id)
        if task.status != "completed":
            raise DependencyError("NOT_COMPLETED", "prerequisite must finish before verification")
        if not verifier.strip() or verifier == task.owner:
            raise DependencyError("NOT_INDEPENDENT", "verification requires a different trusted agent")
        if (isinstance(command, str) or not command
                or any(not isinstance(arg, str) or not arg for arg in command)
                or not token.strip() or "\n" in token or "\r" in token or timeout <= 0):
            raise DependencyError("INVALID_INPUT", "command, single-line token and positive timeout required")
        try:
            run = subprocess.run(list(command), cwd=self.workspace, capture_output=True,
                                 text=True, encoding="utf-8", errors="replace", timeout=timeout)
            output = run.stdout + run.stderr
            passed = run.returncode == 0 and token in run.stdout.splitlines()
            result = Verification(task_id, verifier, passed, run.returncode, output,
                                  "verified" if passed else "command failed or pass token absent")
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or b""
            stderr = exc.stderr or b""
            output = "".join(part.decode("utf-8", errors="replace") if isinstance(part, bytes) else part
                             for part in (stdout, stderr))
            result = Verification(task_id, verifier, False, None, output, "verification timed out")
        except OSError as exc:
            raise DependencyError("EXECUTION_FAILED", f"cannot execute verifier: {exc}") from exc
        if _fingerprint(self.queue.get_task(task_id)) != _fingerprint(task):
            raise DependencyError("TASK_CHANGED", "task changed during verification; evidence rejected")
        with self._lock, self._con:
            self._con.execute("""
                INSERT OR REPLACE INTO dependency_verifications
                (task_id,fingerprint,verifier,passed,returncode,command_json,
                 output,output_sha256,token,reason,created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """, (task_id, _fingerprint(task), verifier, int(result.passed), result.returncode,
                  json.dumps(list(command)), result.output,
                  hashlib.sha256(result.output.encode()).hexdigest(), token, result.reason, utc_now()))
        return result


def main() -> int:
    import pytest

    rc = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "test_apex_084_dep_release.py"), "-q"])
    if rc == 0:
        print("APEX084_DEP_RELEASE_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
