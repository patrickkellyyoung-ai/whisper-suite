"""APEX-050: MCP audit log & instant revocation.

Every MCP tool invocation goes through ``MCPGateway``:

* Grants are SQLite rows (principal, tool allowlist, optional expiry).
  ``check`` reads the DB on **every** call — there is no cache to go
  stale, so ``revoke()`` blocks the very next call, even on a long-lived
  gateway instance.
* Every attempt — allowed, errored, or blocked — is appended to an
  append-only audit table with outcome and latency. Argument payloads are
  redacted (secret-looking keys masked) but a full SHA-256 of the original
  args is stored for integrity verification.
* Denials raise ``PermissionDeniedError`` after the blocked attempt is
  already persisted, so the audit trail is complete even for attacks.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from apex.contracts import ApexError, ToolResult, utc_now

_SECRET_KEY_HINTS = ("password", "passwd", "secret", "token", "api_key", "apikey", "credential")


class PermissionDeniedError(ApexError):
    def __init__(self, message: str, *, code: str = "PERMISSION_DENIED", cause: str | None = None):
        super().__init__(code=code, message=message, cause=cause)
        self.recoverable = False


@dataclass
class Grant:
    grant_id: str
    principal: str
    tools: frozenset[str]
    expires_at: str | None = None
    revoked_at: str | None = None
    revoke_reason: str = ""

    @property
    def revoked(self) -> bool:
        return self.revoked_at is not None

    def is_expired(self, now: str | None = None) -> bool:
        return self.expires_at is not None and (now or utc_now()) >= self.expires_at


@dataclass
class AuditRecord:
    id: int
    at: str
    grant_id: str
    tool: str
    outcome: str  # success | error | blocked
    duration_ms: float
    args_hash: str
    args_redacted: dict[str, Any] = field(default_factory=dict)
    detail: str = ""


def redact_args(args: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in (args or {}).items():
        if any(hint in str(key).lower() for hint in _SECRET_KEY_HINTS):
            out[key] = "***"
        elif isinstance(value, dict):
            out[key] = redact_args(value)
        else:
            out[key] = value
    return out


def _args_hash(args: dict[str, Any]) -> str:
    canonical = json.dumps(args or {}, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class MCPAuditStore:
    """SQLite persistence for grants + append-only invocation audit."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._con = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        with self._lock:
            self._con.executescript(
                """
                CREATE TABLE IF NOT EXISTS grants (
                    grant_id TEXT PRIMARY KEY,
                    principal TEXT NOT NULL,
                    tools_json TEXT NOT NULL,
                    expires_at TEXT,
                    revoked_at TEXT,
                    revoke_reason TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    at TEXT NOT NULL,
                    grant_id TEXT NOT NULL,
                    tool TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    duration_ms REAL NOT NULL,
                    args_hash TEXT NOT NULL,
                    args_redacted_json TEXT NOT NULL,
                    detail TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_audit_grant ON audit(grant_id, id);
                """)
            self._con.commit()

    def close(self) -> None:
        with self._lock:
            self._con.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- grants ------------------------------------------------------------------
    def create_grant(self, grant_id: str, principal: str, tools: list[str],
                     expires_at: str | None = None) -> Grant:
        with self._lock:
            self._con.execute(
                "INSERT INTO grants (grant_id, principal, tools_json, expires_at, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (grant_id, principal, json.dumps(sorted(tools)), expires_at, utc_now()))
            self._con.commit()
        return self.get_grant(grant_id)

    def get_grant(self, grant_id: str) -> Grant | None:
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM grants WHERE grant_id = ?", (grant_id,)).fetchone()
        if row is None:
            return None
        return Grant(grant_id=row["grant_id"], principal=row["principal"],
                     tools=frozenset(json.loads(row["tools_json"])),
                     expires_at=row["expires_at"], revoked_at=row["revoked_at"],
                     revoke_reason=row["revoke_reason"] or "")

    def revoke(self, grant_id: str, reason: str = "") -> Grant:
        """Instantly revoke: the next gateway check (same process) sees it."""
        with self._lock:
            cur = self._con.execute(
                "UPDATE grants SET revoked_at = ?, revoke_reason = ?"
                " WHERE grant_id = ? AND revoked_at IS NULL",
                (utc_now(), str(reason), grant_id))
            self._con.commit()
        if cur.rowcount == 0:
            existing = self.get_grant(grant_id)
            if existing is None:
                raise PermissionDeniedError(f"unknown grant {grant_id!r}", code="GRANT_NOT_FOUND")
            return existing  # already revoked: idempotent
        return self.get_grant(grant_id)

    # -- audit ---------------------------------------------------------------------
    def record(self, grant_id: str, tool: str, outcome: str, duration_ms: float,
               args: dict[str, Any], detail: str = "") -> AuditRecord:
        redacted = redact_args(args or {})
        digest = _args_hash(args or {})
        with self._lock:
            cur = self._con.execute(
                "INSERT INTO audit (at, grant_id, tool, outcome, duration_ms,"
                " args_hash, args_redacted_json, detail) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (utc_now(), grant_id, tool, outcome, float(duration_ms), digest,
                 json.dumps(redacted), str(detail)))
            self._con.commit()
            rid = cur.lastrowid
        return AuditRecord(rid, utc_now(), grant_id, tool, outcome, float(duration_ms),
                           digest, redacted, detail)

    def query(self, *, grant_id: str | None = None, tool: str | None = None,
              outcome: str | None = None, limit: int = 500) -> list[AuditRecord]:
        clauses, params = [], []
        if grant_id is not None:
            clauses.append("grant_id = ?"); params.append(grant_id)
        if tool is not None:
            clauses.append("tool = ?"); params.append(tool)
        if outcome is not None:
            clauses.append("outcome = ?"); params.append(outcome)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock:
            rows = self._con.execute(
                f"SELECT * FROM audit {where} ORDER BY id LIMIT ?", (*params, int(limit))).fetchall()
        return [AuditRecord(r["id"], r["at"], r["grant_id"], r["tool"], r["outcome"],
                            float(r["duration_ms"]), r["args_hash"],
                            json.loads(r["args_redacted_json"]), r["detail"])
                for r in rows]


class MCPGateway:
    """Tool dispatcher gated by grants, auditing every attempt."""

    def __init__(self, store: MCPAuditStore):
        self.store = store
        self._tools: dict[str, Callable[..., Any]] = {}
        self._lock = threading.RLock()

    def register_tool(self, name: str, fn: Callable[..., Any]) -> None:
        with self._lock:
            self._tools[name] = fn

    def _authorize(self, grant_id: str, tool: str) -> Grant:
        grant = self.store.get_grant(grant_id)  # fresh DB read every call: instant revocation
        if grant is None:
            raise PermissionDeniedError(f"unknown grant {grant_id!r}", code="GRANT_NOT_FOUND")
        if grant.revoked:
            raise PermissionDeniedError(
                f"grant {grant_id!r} revoked at {grant.revoked_at}: {grant.revoke_reason}",
                code="GRANT_REVOKED")
        if grant.is_expired():
            raise PermissionDeniedError(f"grant {grant_id!r} expired at {grant.expires_at}",
                                        code="GRANT_EXPIRED")
        if tool not in grant.tools:
            raise PermissionDeniedError(
                f"grant {grant_id!r} does not allow tool {tool!r}", code="TOOL_NOT_ALLOWED")
        return grant

    def call(self, grant_id: str, tool: str, args: dict[str, Any] | None = None) -> ToolResult:
        args = dict(args or {})
        fn = self._tools.get(tool)
        t0 = time.perf_counter()
        try:
            self._authorize(grant_id, tool)
        except PermissionDeniedError as exc:
            self.store.record(grant_id, tool, "blocked",
                              (time.perf_counter() - t0) * 1000, args, str(exc))
            raise
        if fn is None:
            self.store.record(grant_id, tool, "blocked",
                              (time.perf_counter() - t0) * 1000, args, "tool not registered")
            raise PermissionDeniedError(f"tool {tool!r} is not registered", code="TOOL_NOT_FOUND")
        try:
            output = fn(**args)
        except Exception as exc:  # tool failure is audited, then propagated typed
            self.store.record(grant_id, tool, "error",
                              (time.perf_counter() - t0) * 1000, args, f"{type(exc).__name__}: {exc}")
            raise
        duration = (time.perf_counter() - t0) * 1000
        self.store.record(grant_id, tool, "success", duration, args)
        return ToolResult(tool_call_id=f"{grant_id}:{tool}", name=tool, ok=True,
                          output="" if output is None else str(output), duration_ms=duration)
