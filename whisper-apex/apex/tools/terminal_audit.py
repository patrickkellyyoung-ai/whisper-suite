"""Durable, append-only command history; hashes cover captured output, not hidden bytes."""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from apex.contracts import ApexError, utc_now

if TYPE_CHECKING:
    from apex.tools.terminal_runner import CommandResult


class TerminalAuditError(ApexError):
    def __init__(self, message: str):
        super().__init__("TERMINAL_AUDIT_INPUT", message)


def _text(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TerminalAuditError(f"{name} must be a non-empty string")
    return value


def _bytes(value: str | bytes, name: str) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8")
    raise TerminalAuditError(f"{name} must be captured text or bytes")


def output_hash(stdout: str | bytes, stderr: str | bytes) -> str:
    """SHA-256 of length-prefixed stdout and stderr, keeping stream boundaries."""
    out, err = _bytes(stdout, "stdout"), _bytes(stderr, "stderr")
    return hashlib.sha256(len(out).to_bytes(8, "big") + out +
                          len(err).to_bytes(8, "big") + err).hexdigest()


class TerminalAudit:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._conn = sqlite3.connect(str(self.db_path), timeout=30, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS terminal_commands (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL,
                command TEXT NOT NULL,
                argv_json TEXT,
                approval_id TEXT,
                workspace TEXT NOT NULL,
                exit_code INTEGER,
                duration_ms REAL NOT NULL,
                output_hash TEXT NOT NULL,
                stdout_hash TEXT NOT NULL,
                stderr_hash TEXT NOT NULL,
                stdout_bytes INTEGER NOT NULL,
                stderr_bytes INTEGER NOT NULL,
                timed_out INTEGER NOT NULL,
                stdout_truncated INTEGER NOT NULL,
                stderr_truncated INTEGER NOT NULL,
                error TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS terminal_commands_task ON terminal_commands(task_id, id);
            CREATE TRIGGER IF NOT EXISTS terminal_commands_no_update
                BEFORE UPDATE ON terminal_commands BEGIN
                    SELECT RAISE(ABORT, 'terminal command audit is append-only');
                END;
            CREATE TRIGGER IF NOT EXISTS terminal_commands_no_delete
                BEFORE DELETE ON terminal_commands BEGIN
                    SELECT RAISE(ABORT, 'terminal command audit is append-only');
                END;
        """)
        self._conn.commit()

    def validate_context(self, task_id: str, workspace: str | Path, approval_id: str | None) -> str:
        with self._lock:
            self._ensure_open()
        task_id = _text(task_id, "task_id")
        if approval_id is not None:
            _text(approval_id, "approval_id")
        if not isinstance(workspace, (str, Path)) or not str(workspace).strip():
            raise TerminalAuditError("workspace is required")
        path = Path(workspace)
        if not path.is_absolute():
            raise TerminalAuditError("workspace must be absolute")
        return str(path.resolve())

    def _ensure_open(self) -> None:
        if self._closed:
            raise TerminalAuditError("terminal audit is closed")

    def record(
        self, task_id: str, *, command: str, workspace: str | Path,
        approval_id: str | None, exit_code: int | None,
        stdout: str | bytes, stderr: str | bytes, duration_ms: float = 0.0,
        argv: Sequence[str] | None = None, timed_out: bool = False,
        stdout_truncated: bool = False, stderr_truncated: bool = False,
        error: str | None = None,
    ) -> int:
        workdir = self.validate_context(task_id, workspace, approval_id)
        _text(command, "command")
        if argv is not None:
            if isinstance(argv, (str, bytes)) or not argv or any(not isinstance(arg, str) for arg in argv):
                raise TerminalAuditError("argv must be a non-empty sequence of strings")
            _text(argv[0], "argv executable")
        if exit_code is not None and (isinstance(exit_code, bool) or not isinstance(exit_code, int)):
            raise TerminalAuditError("exit_code must be an integer or explicitly unavailable")
        if any(type(flag) is not bool for flag in (timed_out, stdout_truncated, stderr_truncated)):
            raise TerminalAuditError("timeout and truncation flags must be booleans")
        if error is not None:
            _text(error, "error")
        if exit_code is None and not (timed_out or error):
            raise TerminalAuditError("missing exit code requires a timeout or execution error")
        if (isinstance(duration_ms, bool) or not isinstance(duration_ms, (int, float))
                or not math.isfinite(duration_ms) or duration_ms < 0):
            raise TerminalAuditError("duration_ms must be finite and non-negative")
        out, err = _bytes(stdout, "stdout"), _bytes(stderr, "stderr")
        with self._lock:
            self._ensure_open()
            with self._conn:
                cursor = self._conn.execute("""
                    INSERT INTO terminal_commands
                    (task_id, command, argv_json, approval_id, workspace, exit_code,
                     duration_ms, output_hash, stdout_hash, stderr_hash, stdout_bytes,
                     stderr_bytes, timed_out, stdout_truncated, stderr_truncated, error, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (task_id, command, json.dumps(list(argv)) if argv is not None else None,
                      approval_id, workdir, exit_code, float(duration_ms), output_hash(out, err),
                      hashlib.sha256(out).hexdigest(), hashlib.sha256(err).hexdigest(),
                      len(out), len(err), int(timed_out), int(stdout_truncated),
                      int(stderr_truncated), error, utc_now()))
                return int(cursor.lastrowid)

    def record_result(
        self, task_id: str, result: CommandResult, *, workspace: str | Path,
        approval_id: str | None, argv: Sequence[str] | None = None,
    ) -> int:
        return self.record(task_id, command=result.command, workspace=workspace,
                           approval_id=approval_id, exit_code=result.exit_code,
                           stdout=result.stdout, stderr=result.stderr, duration_ms=result.duration_ms,
                           argv=argv, timed_out=result.timed_out,
                           stdout_truncated=result.stdout_truncated, stderr_truncated=result.stderr_truncated)

    def record_completed(
        self, task_id: str, result: subprocess.CompletedProcess, *, workspace: str | Path,
        approval_id: str | None, duration_ms: float = 0.0,
    ) -> int:
        args = result.args
        if isinstance(args, str):
            command, argv = args, None
        else:
            if not isinstance(args, (list, tuple)) or any(not isinstance(arg, str) for arg in args):
                raise TerminalAuditError("completed command must have string or string-sequence arguments")
            command, argv = subprocess.list2cmdline(args), args
        return self.record(task_id, command=command, argv=argv, workspace=workspace,
                           approval_id=approval_id, exit_code=result.returncode,
                           stdout=result.stdout, stderr=result.stderr, duration_ms=duration_ms)

    def history(self, task_id: str, *, after_id: int = 0, limit: int | None = None) -> list[dict]:
        _text(task_id, "task_id")
        if isinstance(after_id, bool) or not isinstance(after_id, int) or after_id < 0:
            raise TerminalAuditError("after_id must be a non-negative integer")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
            raise TerminalAuditError("limit must be a positive integer")
        query = "SELECT * FROM terminal_commands WHERE task_id=? AND id>? ORDER BY id"
        params = [task_id, after_id]
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(query, params).fetchall()
        records = []
        for row in rows:
            record = dict(row)
            encoded = record.pop("argv_json")
            record["argv"] = json.loads(encoded) if encoded is not None else None
            for flag in ("timed_out", "stdout_truncated", "stderr_truncated"):
                record[flag] = bool(record[flag])
            records.append(record)
        return records

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def main() -> int:
    import pytest

    code = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" /
                           "test_apex_035_terminal_audit.py"), "-q", "-s"])
    if code == 0:
        print("APEX-035 PASS: real command history survives reopen, failures and concurrent writers")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
