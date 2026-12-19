"""MCP audit log writer for Whisper APEX v2.0.

APEX2-055-R2. Every MCP tool call is recorded in a WAL-mode SQLite table, and the
log can be exported as JSONL (one JSON object per line) for review.

Rows: ts (float epoch seconds), server, tool, ok (0/1), duration_ms, args_hash,
error (text or NULL). Arguments are stored only as a SHA-256 hash of their
canonical JSON, never raw, so secrets passed to tools are not written to disk.
"""

import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

PASS_TOKEN = "PASS APEX2-055-R2 mcp_audit_log"
SCHEMA = (
    "CREATE TABLE IF NOT EXISTS mcp_audit ("
    " id INTEGER PRIMARY KEY AUTOINCREMENT,"
    " ts REAL NOT NULL,"
    " server TEXT NOT NULL,"
    " tool TEXT NOT NULL,"
    " ok INTEGER NOT NULL CHECK (ok IN (0, 1)),"
    " duration_ms REAL NOT NULL CHECK (duration_ms >= 0),"
    " args_hash TEXT NOT NULL,"
    " error TEXT"
    ")"
)


def hash_args(args):
    """Stable SHA-256 of canonical JSON arguments (sorted keys, no spaces)."""
    canon = json.dumps(args, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


class McpAuditLog:
    def __init__(self, db_path):
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(SCHEMA)
        self._conn.commit()

    def close(self):
        self._conn.close()

    def record(self, server, tool, args, ok, duration_ms, error=None, ts=None):
        """Append one audit row. Returns the new row id."""
        if not server or not tool:
            raise ValueError("server and tool are required")
        if duration_ms < 0:
            raise ValueError("duration_ms must be >= 0")
        now = time.time() if ts is None else float(ts)
        cur = self._conn.execute(
            "INSERT INTO mcp_audit(ts, server, tool, ok, duration_ms, args_hash, error)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (now, server, tool, 1 if ok else 0, float(duration_ms), hash_args(args),
             None if error is None else str(error)),
        )
        self._conn.commit()
        return cur.lastrowid

    def query(self, server=None, tool=None, only_failures=False, limit=None):
        """Return matching rows as dicts, oldest first."""
        sql = "SELECT id, ts, server, tool, ok, duration_ms, args_hash, error FROM mcp_audit WHERE 1=1"
        params = []
        if server is not None:
            sql += " AND server=?"
            params.append(server)
        if tool is not None:
            sql += " AND tool=?"
            params.append(tool)
        if only_failures:
            sql += " AND ok=0"
        sql += " ORDER BY id"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        cols = ("id", "ts", "server", "tool", "ok", "duration_ms", "args_hash", "error")
        return [{c: v for c, v in zip(cols, r)} for r in self._conn.execute(sql, params)]

    def export_jsonl(self, out_path, **filters):
        """Write matching rows to a JSONL file. Returns the row count."""
        rows = self.query(**filters)
        out = Path(out_path)
        with out.open("w", encoding="utf-8", newline="\n") as fh:
            for row in rows:
                row = dict(row, ok=bool(row["ok"]))
                fh.write(json.dumps(row, sort_keys=True) + "\n")
        return len(rows)


def _selftest():
    import os
    import tempfile

    workdir = tempfile.mkdtemp(prefix="apex2_055_")
    db = os.path.join(workdir, "audit.db")
    log = McpAuditLog(db)
    try:
        # WAL mode is actually enabled on disk
        mode = log._conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode.lower() == "wal", mode

        secret_args = {"path": "C:/notes.txt", "token": "sk-SECRET-123"}
        rid1 = log.record("fs", "read_file", secret_args, True, 12.5, ts=1000.0)
        rid2 = log.record("fs", "write_file", {"path": "x"}, False, 3.0,
                          error="permission denied", ts=1001.0)
        rid3 = log.record("git", "status", {}, True, 0.0, ts=1002.0)
        assert (rid1, rid2, rid3) == (1, 2, 3)

        rows = log.query()
        assert [r["tool"] for r in rows] == ["read_file", "write_file", "status"]
        assert rows[0]["ok"] == 1 and rows[1]["ok"] == 0
        assert rows[1]["error"] == "permission denied"
        assert rows[0]["args_hash"] == hash_args(secret_args)
        assert len(rows[0]["args_hash"]) == 64

        # arguments are hashed canonically: key order does not matter
        assert hash_args({"a": 1, "b": 2}) == hash_args({"b": 2, "a": 1})
        assert hash_args({"a": 1}) != hash_args({"a": 2})

        # secret never written to the database file in plain text
        log.close()
        raw = Path(db).read_bytes()
        assert b"sk-SECRET-123" not in raw

        log = McpAuditLog(db)
        assert len(log.query(server="fs")) == 2
        assert len(log.query(tool="status")) == 1
        assert [r["id"] for r in log.query(only_failures=True)] == [2]
        assert len(log.query(limit=1)) == 1

        # validation
        for bad in (
            lambda: log.record("", "t", {}, True, 1.0),
            lambda: log.record("s", "", {}, True, 1.0),
            lambda: log.record("s", "t", {}, True, -1.0),
        ):
            try:
                bad()
                raise AssertionError("invalid record accepted")
            except ValueError:
                pass

        # JSONL export: one valid object per line, filters honoured
        out = os.path.join(workdir, "audit.jsonl")
        n = log.export_jsonl(out)
        assert n == 3
        lines = Path(out).read_text(encoding="utf-8").splitlines()
        assert len(lines) == 3
        parsed = [json.loads(x) for x in lines]
        assert parsed[1]["ok"] is False and parsed[1]["error"] == "permission denied"
        assert log.export_jsonl(os.path.join(workdir, "f.jsonl"), server="git") == 1
    finally:
        log.close()
    return True


def main(argv=None):
    _selftest()
    print("SELFTEST OK")
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
