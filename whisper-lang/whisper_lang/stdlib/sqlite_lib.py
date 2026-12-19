"""Result-based SQLite helper (WHISP-296).

Queries return typed dict rows. SQL failures come back as ``Err`` instead
of a traceback. A transaction commits only when the callback returns ``Ok``.
"""
from __future__ import annotations

import sys

# Running this file directly puts stdlib/ on sys.path, which shadows the
# stdlib `collections` package with whisper_lang/stdlib/collections.py.
if __name__ == "__main__" and sys.path:
    sys.path.pop(0)

import sqlite3
from dataclasses import dataclass
from typing import Callable, Optional, Sequence


@dataclass(frozen=True)
class SqliteError:
    code: str
    message: str


@dataclass(frozen=True)
class Result:
    ok: bool
    value: object = None
    error: Optional[SqliteError] = None

    def unwrap(self):
        if not self.ok or self.error is None and self.ok is False:
            raise RuntimeError("unwrap of Err")
        if not self.ok:
            raise RuntimeError(f"unwrap of Err({self.error.code}: {self.error.message})")
        return self.value


def Ok(value=None) -> Result:
    return Result(True, value, None)


def Err(code: str, message: str) -> Result:
    return Result(False, None, SqliteError(code, message))


class Database:
    def __init__(self, connection: sqlite3.Connection, path: str) -> None:
        self.path = path
        self._conn = connection
        self._conn.row_factory = sqlite3.Row

    @classmethod
    def open(cls, path: str) -> Result:
        if not isinstance(path, str) or not path.strip():
            return Err("EINVAL", "database path is required")
        try:
            connection = sqlite3.connect(path)
        except sqlite3.Error as exc:
            return Err("SQLITE", str(exc))
        return Ok(cls(connection, path))

    def close(self) -> Result:
        try:
            self._conn.close()
        except sqlite3.Error as exc:
            return Err("SQLITE", str(exc))
        return Ok(None)

    def execute(self, sql: str, params: Sequence = ()) -> Result:
        if not isinstance(sql, str) or not sql.strip():
            return Err("EINVAL", "sql is required")
        try:
            already = self._conn.in_transaction
            cursor = self._conn.execute(sql, tuple(params))
            if not already:
                self._conn.commit()
        except sqlite3.Error as exc:
            return Err("SQLITE", str(exc))
        return Ok({"rowcount": cursor.rowcount, "lastrowid": cursor.lastrowid})

    def query(self, sql: str, params: Sequence = ()) -> Result:
        if not isinstance(sql, str) or not sql.strip():
            return Err("EINVAL", "sql is required")
        try:
            cursor = self._conn.execute(sql, tuple(params))
            rows = [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error as exc:
            return Err("SQLITE", str(exc))
        return Ok(rows)

    def transaction(self, work: Callable[["Database"], Result]) -> Result:
        if not callable(work):
            return Err("EINVAL", "transaction work must be callable")
        try:
            self._conn.execute("BEGIN")
            result = work(self)
        except sqlite3.Error as exc:
            self._conn.rollback()
            return Err("SQLITE", str(exc))
        if not isinstance(result, Result):
            self._conn.rollback()
            return Err("EINVAL", "transaction work must return a Result")
        if not result.ok:
            self._conn.rollback()
            return result
        try:
            self._conn.commit()
        except sqlite3.Error as exc:
            self._conn.rollback()
            return Err("SQLITE", str(exc))
        return result


def _self_test() -> None:
    opened = Database.open(":memory:")
    assert opened.ok is True
    db = opened.unwrap()
    made = db.execute("CREATE TABLE item (id INTEGER PRIMARY KEY, name TEXT NOT NULL, qty INTEGER)")
    assert made.ok is True
    bad = db.execute("INSERT INTO missing (name) VALUES (?)", ("x",))
    assert bad.ok is False and bad.error.code == "SQLITE"
    inserted = db.execute("INSERT INTO item (name, qty) VALUES (?, ?)", ("bolt", 3))
    assert inserted.ok is True
    rows = db.query("SELECT name, qty FROM item WHERE name = ?", ("bolt",))
    assert rows.ok is True
    assert rows.unwrap() == [{"name": "bolt", "qty": 3}]

    def work(handle: Database) -> Result:
        handle._conn.execute("INSERT INTO item (name, qty) VALUES (?, ?)", ("nut", 1))
        return Err("CANCEL", "stop")

    cancelled = db.transaction(work)
    assert cancelled.ok is False
    left = db.query("SELECT name FROM item ORDER BY id")
    assert [row["name"] for row in left.unwrap()] == ["bolt"]
    blank = Database.open("  ")
    assert blank.ok is False and blank.error.code == "EINVAL"
    db.close()
    print("WHISP_296_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("sqlite_lib.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
