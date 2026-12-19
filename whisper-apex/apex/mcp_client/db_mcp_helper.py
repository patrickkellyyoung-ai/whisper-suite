"""Built-in SQLite/Postgres read-only MCP bridge helper for Whisper APEX v2.0."""
from __future__ import annotations

import re
import sqlite3
from typing import Any, Dict, List, Optional, Sequence


class ReadOnlyViolationError(ValueError):
    """Raised when a non-read-only SQL statement is submitted."""


_ALLOWED_PREFIXES = ("select", "with", "explain", "pragma", "show", "describe")
_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|vacuum|replace|truncate|grant|revoke|merge|call|exec)\b",
    re.IGNORECASE,
)


def validate_readonly_sql(sql: str) -> str:
    """Validate that SQL is a single read-only query; returns cleaned SQL."""
    if not sql or not isinstance(sql, str):
        raise ReadOnlyViolationError("SQL query must be a non-empty string")

    cleaned = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    cleaned = re.sub(r"--[^\n]*", " ", cleaned).strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    if not cleaned:
        raise ReadOnlyViolationError("Empty SQL query after stripping comments")
    if ";" in cleaned:
        raise ReadOnlyViolationError("Multiple SQL statements are not permitted")

    first_word = cleaned.split(None, 1)[0].lower()
    if first_word not in _ALLOWED_PREFIXES:
        raise ReadOnlyViolationError(f"Statement starting with {first_word!r} is not read-only")

    if _FORBIDDEN_KEYWORDS.search(cleaned):
        raise ReadOnlyViolationError("Mutating or DDL SQL keyword detected in read-only bridge")

    return cleaned


class ReadOnlyDbMcpBridge:
    """Read-only SQLite/Postgres MCP tool bridge."""

    def __init__(self, dsn_or_path: str, max_rows: int = 500) -> None:
        if not dsn_or_path:
            raise ValueError("dsn_or_path must be non-empty")
        self.dsn_or_path = dsn_or_path
        self.max_rows = max(1, int(max_rows))
        self.is_postgres = dsn_or_path.startswith(("postgres://", "postgresql://"))

    def _connect_sqlite(self) -> sqlite3.Connection:
        if self.dsn_or_path == ":memory:":
            conn = sqlite3.connect(":memory:")
        else:
            conn = sqlite3.connect(f"file:{self.dsn_or_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        return conn

    def list_tools(self) -> List[Dict[str, Any]]:
        return [
            {"name": "db_list_tables", "description": "List tables in the database"},
            {"name": "db_describe_table", "description": "Describe columns of a table"},
            {"name": "db_query", "description": "Execute a read-only SQL query"},
        ]

    def query(self, sql: str, params: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
        cleaned = validate_readonly_sql(sql)
        if self.is_postgres:
            raise NotImplementedError("Postgres driver not configured in offline environment")

        conn = self._connect_sqlite()
        try:
            cur = conn.execute(cleaned, tuple(params or ()))
            rows = cur.fetchmany(self.max_rows)
            columns = [d[0] for d in (cur.description or [])]
            return {
                "ok": True,
                "columns": columns,
                "rows": [dict(r) for r in rows],
                "row_count": len(rows),
            }
        finally:
            conn.close()

    def list_tables(self) -> List[str]:
        res = self.query(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        return [r["name"] for r in res["rows"]]

    def describe_table(self, table_name: str) -> List[Dict[str, Any]]:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table_name or ""):
            raise ValueError(f"Invalid table name: {table_name!r}")
        res = self.query(f"PRAGMA table_info({table_name})")
        return res["rows"]

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        args = arguments or {}
        if name == "db_list_tables":
            return {"ok": True, "tables": self.list_tables()}
        if name == "db_describe_table":
            return {"ok": True, "columns": self.describe_table(args.get("table", ""))}
        if name == "db_query":
            return self.query(args.get("sql", ""), args.get("params"))
        raise ValueError(f"Unknown MCP DB tool: {name!r}")
