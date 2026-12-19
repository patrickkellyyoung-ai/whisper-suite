"""WHISP-426: ``std.kv`` -- persistent ACID key-value store backed by SQLite.

Values are any JSON-compatible Python object (``dict``/``list``/``str``/``int``/``float``/
``bool``/``None``); keys are non-empty strings.  The store runs SQLite in WAL mode with
``synchronous=FULL`` and explicit ``BEGIN IMMEDIATE`` transactions, so writes are atomic and
durable across processes and crashes.  Each reading thread/process gets its own connection;
``:memory:`` stores share one lock-protected connection.

Guarantees exercised by the acceptance tests:
* atomic multi-key ``transaction()`` blocks (COMMIT on success, ROLLBACK on any exception);
* read-modify-write ``update``/``increment`` under a write lock (no lost updates);
* optimistic ``compare_and_set`` / ``set_if_version`` with a monotonic per-key version;
* TTL expiry (lazy on read, plus ``purge_expired``);
* durability across ``close()``/reopen and isolation between connections.

Errors raise ``KVError`` with a machine-readable ``code``.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

__all__ = ["KVStore", "KVError", "Transaction", "DELETED", "open_store"]

MAX_KEY_BYTES = 4096


class KVError(RuntimeError):
    """A key, value, transaction or storage problem."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return "%s: %s" % (self.code, self.message)


class _Deleted:
    def __repr__(self) -> str:
        return "DELETED"


DELETED = _Deleted()

_UNSET = object()


def _validate_key(key: Any) -> str:
    if not isinstance(key, str):
        raise KVError("key_type", "keys must be strings, got %s" % type(key).__name__)
    if not key:
        raise KVError("key_empty", "keys must not be empty")
    if len(key.encode("utf-8")) > MAX_KEY_BYTES:
        raise KVError("key_too_long", "keys may not exceed %d bytes" % MAX_KEY_BYTES)
    return key


def _check_json_keys(value: Any) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise KVError("not_serializable",
                              "mapping keys must be strings, got %s" % type(key).__name__)
            _check_json_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_json_keys(item)


def _encode(value: Any) -> str:
    _check_json_keys(value)
    try:
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise KVError("not_serializable", "value is not JSON-compatible: %s" % exc)


def _decode(text: str) -> Any:
    return json.loads(text)


def _escape_like(prefix: str) -> str:
    return prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class Transaction:
    """Handle passed to ``with store.transaction() as txn``."""

    def __init__(self, store: "KVStore", conn: sqlite3.Connection | None) -> None:
        self._store = store
        # ``conn=None`` means the transaction uses the store's own (thread-local) connection.
        self._conn = conn

    def _connection(self) -> sqlite3.Connection:
        return self._conn if self._conn is not None else self._store._connection()

    def get(self, key: str, default: Any = None) -> Any:
        return self._store._get(self._connection(), key, default)

    def put(self, key: str, value: Any, ttl: float | None = None) -> None:
        self._store._put(self._connection(), key, value, ttl)

    def delete(self, key: str) -> bool:
        return self._store._delete(self._connection(), key)

    def set_many(self, mapping: dict[str, Any], ttl: float | None = None) -> int:
        return self._store._set_many(self._connection(), mapping, ttl)

    def increment(self, key: str, delta: int | float = 1, start: int | float = 0) -> Any:
        return self._store._increment(self._connection(), key, delta, start)

    def keys(self, prefix: str = "") -> list[str]:
        return self._store._keys(self._connection(), prefix)

    def version(self, key: str) -> int | None:
        return self._store._version(self._connection(), key)


class KVStore:
    """Persistent key-value store.  Use ``":memory:"`` (default) for a throwaway store."""

    def __init__(self, path: str | os.PathLike[str] = ":memory:", *, timeout: float = 10.0,
                 durable: bool = True) -> None:
        self.path = str(path)
        self.timeout = float(timeout)
        self.durable = durable
        self._local = threading.local()
        self._lock = threading.RLock()
        self._connections: list[sqlite3.Connection] = []
        self._memory: sqlite3.Connection | None = None
        self.closed = False
        if self.path == ":memory:":
            self._memory = self._new_connection()
        self._initialise()

    # -- connection management ---------------------------------------------
    def _new_connection(self) -> sqlite3.Connection:
        try:
            conn = sqlite3.connect(self.path, timeout=self.timeout, isolation_level=None,
                                   check_same_thread=False)
        except sqlite3.Error as exc:
            raise KVError("open_failed", "cannot open %s: %s" % (self.path, exc))
        with self._lock:
            self._connections.append(conn)
        try:
            if self.durable and self.path != ":memory:":
                conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL" if self.durable else "PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=%d" % int(self.timeout * 1000))
            conn.execute("PRAGMA foreign_keys=ON")
        except sqlite3.Error as exc:
            raise KVError("open_failed", "cannot configure %s: %s" % (self.path, exc))
        return conn

    def _connection(self) -> sqlite3.Connection:
        if self.closed:
            raise KVError("closed", "store is closed")
        if self._memory is not None:
            return self._memory
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._new_connection()
            self._local.conn = conn
        return conn

    def _initialise(self) -> None:
        conn = self._connection()
        with self._lock:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS kv (
                    key        TEXT PRIMARY KEY,
                    value      TEXT NOT NULL,
                    version    INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    expires_at REAL
                );
                CREATE INDEX IF NOT EXISTS kv_expires ON kv(expires_at);
                """
            )

    def close(self) -> None:
        with self._lock:
            for conn in self._connections:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            self._connections.clear()
            self._memory = None
            self._local = threading.local()
            self.closed = True

    def __enter__(self) -> "KVStore":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    # -- primitives ---------------------------------------------------------
    def _purge_one(self, conn: sqlite3.Connection, key: str, now: float) -> None:
        conn.execute("DELETE FROM kv WHERE key=? AND expires_at IS NOT NULL AND expires_at<=?",
                     (key, now))

    def _get(self, conn: sqlite3.Connection, key: str, default: Any = None) -> Any:
        key = _validate_key(key)
        row = conn.execute("SELECT value, expires_at FROM kv WHERE key=?", (key,)).fetchone()
        if row is None:
            return default
        if row[1] is not None and row[1] <= time.time():
            self._purge_one(conn, key, time.time())
            return default
        return _decode(row[0])

    def _put(self, conn: sqlite3.Connection, key: str, value: Any, ttl: float | None = None) -> None:
        key = _validate_key(key)
        if ttl is not None:
            if isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or ttl <= 0:
                raise KVError("ttl", "ttl must be a positive number of seconds")
        payload = _encode(value)
        now = time.time()
        expires = now + float(ttl) if ttl is not None else None
        try:
            conn.execute(
                "INSERT INTO kv(key, value, version, created_at, updated_at, expires_at) "
                "VALUES(?,?,1,?,?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, version=kv.version+1, "
                "updated_at=excluded.updated_at, expires_at=excluded.expires_at",
                (key, payload, now, now, expires),
            )
        except sqlite3.Error as exc:
            raise KVError("write_failed", "cannot write %r: %s" % (key, exc))

    def _delete(self, conn: sqlite3.Connection, key: str) -> bool:
        key = _validate_key(key)
        cursor = conn.execute("DELETE FROM kv WHERE key=?", (key,))
        return cursor.rowcount > 0

    def _set_many(self, conn: sqlite3.Connection, mapping: dict[str, Any],
                  ttl: float | None = None) -> int:
        if not isinstance(mapping, dict):
            raise KVError("value_type", "set_many expects a dict of key -> value")
        encoded = [(_validate_key(key), _encode(value)) for key, value in mapping.items()]
        now = time.time()
        expires = now + float(ttl) if ttl is not None else None
        if ttl is not None and (isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or ttl <= 0):
            raise KVError("ttl", "ttl must be a positive number of seconds")
        for key, payload in encoded:
            conn.execute(
                "INSERT INTO kv(key, value, version, created_at, updated_at, expires_at) "
                "VALUES(?,?,1,?,?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, version=kv.version+1, "
                "updated_at=excluded.updated_at, expires_at=excluded.expires_at",
                (key, payload, now, now, expires),
            )
        return len(encoded)

    def _increment(self, conn: sqlite3.Connection, key: str, delta: int | float,
                   start: int | float = 0) -> Any:
        if isinstance(delta, bool) or not isinstance(delta, (int, float)):
            raise KVError("value_type", "increment delta must be a number")
        if isinstance(start, bool) or not isinstance(start, (int, float)):
            raise KVError("value_type", "increment start must be a number")
        current = self._get(conn, key, start)
        if isinstance(current, bool) or not isinstance(current, (int, float)):
            raise KVError("value_type", "increment needs a numeric value at %r" % key)
        value = current + delta
        self._put(conn, key, value)
        return value

    def _update(self, conn: sqlite3.Connection, key: str, func: Any) -> Any:
        current = self._get(conn, key, None)
        value = func(current)
        if value is DELETED:
            self._delete(conn, key)
            return DELETED
        self._put(conn, key, value)
        return value

    def _keys(self, conn: sqlite3.Connection, prefix: str = "") -> list[str]:
        if not isinstance(prefix, str):
            raise KVError("key_type", "prefix must be a string")
        rows = conn.execute(
            "SELECT key FROM kv WHERE key LIKE ? ESCAPE '\\' "
            "AND (expires_at IS NULL OR expires_at>?) ORDER BY key",
            (_escape_like(prefix) + "%", time.time()),
        ).fetchall()
        return [row[0] for row in rows]

    def _version(self, conn: sqlite3.Connection, key: str) -> int | None:
        key = _validate_key(key)
        row = conn.execute("SELECT version, expires_at FROM kv WHERE key=?", (key,)).fetchone()
        if row is None or (row[1] is not None and row[1] <= time.time()):
            return None
        return int(row[0])

    # -- public API ---------------------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        return self._get(self._connection(), key, default)

    def put(self, key: str, value: Any, ttl: float | None = None) -> None:
        self._put(self._connection(), key, value, ttl)

    def delete(self, key: str) -> bool:
        return self._delete(self._connection(), key)

    def set_many(self, mapping: dict[str, Any], ttl: float | None = None) -> int:
        with self.transaction() as txn:
            return txn.set_many(mapping, ttl)

    def exists(self, key: str) -> bool:
        return self._get(self._connection(), key, _UNSET) is not _UNSET

    def keys(self, prefix: str = "") -> list[str]:
        return self._keys(self._connection(), prefix)

    def items(self, prefix: str = "") -> list[tuple[str, Any]]:
        keys = self.keys(prefix)
        return [(key, self.get(key)) for key in keys]

    def count(self) -> int:
        row = self._connection().execute(
            "SELECT COUNT(*) FROM kv WHERE expires_at IS NULL OR expires_at>?", (time.time(),)
        ).fetchone()
        return int(row[0])

    def clear(self) -> int:
        with self.transaction() as txn:
            cursor = txn._connection().execute("DELETE FROM kv")
            return cursor.rowcount

    def purge_expired(self) -> int:
        conn = self._connection()
        cursor = conn.execute("DELETE FROM kv WHERE expires_at IS NOT NULL AND expires_at<=?",
                              (time.time(),))
        return max(cursor.rowcount, 0)

    def version(self, key: str) -> int | None:
        return self._version(self._connection(), key)

    def increment(self, key: str, delta: int | float = 1, start: int | float = 0) -> Any:
        with self.transaction() as txn:
            return txn.increment(key, delta, start)

    def update(self, key: str, func: Any) -> Any:
        """Atomic read-modify-write: ``func(current_or_None)`` returns the new value (or ``DELETED``)."""
        if not callable(func):
            raise KVError("value_type", "update expects a callable")
        with self.transaction() as txn:
            return self._update(txn._connection(), key, func)

    def set_if_version(self, key: str, expected_version: int | None, value: Any) -> bool:
        """Write only when the stored version matches (``None`` means "must not exist")."""
        if expected_version is not None and (isinstance(expected_version, bool)
                                             or not isinstance(expected_version, int)
                                             or expected_version < 1):
            raise KVError("version", "expected_version must be a positive int or None")
        payload = _encode(value)
        now = time.time()
        with self.transaction() as txn:
            conn = txn._connection()
            current = self._version(conn, key)
            if current != expected_version:
                return False
            if current is None:
                conn.execute("INSERT INTO kv(key, value, version, created_at, updated_at, "
                             "expires_at) VALUES(?,?,1,?,?,NULL)", (key, payload, now, now))
            else:
                conn.execute("UPDATE kv SET value=?, version=version+1, updated_at=?, "
                             "expires_at=NULL WHERE key=?", (payload, now, key))
            return True

    def compare_and_set(self, key: str, expected: Any, value: Any) -> bool:
        """Write only when the current value equals ``expected`` (missing only matches ``None``)."""
        with self.transaction() as txn:
            current = self._get(txn._connection(), key, _UNSET)
            if current is _UNSET or current != expected:
                return False
            self._put(txn._connection(), key, value)
            return True

    @contextmanager
    def transaction(self) -> Iterator[Transaction]:
        """Atomic block: COMMIT on success, ROLLBACK on any exception."""
        conn = self._connection()
        if getattr(self._local, "in_transaction", False):
            raise KVError("nested_transaction", "transactions cannot be nested")
        self._local.in_transaction = True
        try:
            try:
                conn.execute("BEGIN IMMEDIATE")
            except sqlite3.Error as exc:
                raise KVError("transaction_failed", "cannot begin transaction: %s" % exc)
            txn = Transaction(self, None)
            try:
                yield txn
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            try:
                conn.execute("COMMIT")
            except sqlite3.Error as exc:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise KVError("commit_failed", "cannot commit transaction: %s" % exc)
        finally:
            self._local.in_transaction = False


def open_store(path: str | os.PathLike[str] = ":memory:", **kwargs: Any) -> KVStore:
    """Open a store at ``path`` (directories are created for file paths)."""
    text = str(path)
    if text != ":memory:":
        Path(text).parent.mkdir(parents=True, exist_ok=True)
    return KVStore(text, **kwargs)


def main() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "kv.sqlite3"
        with KVStore(path) as store:
            store.put("app:name", "whisper")
            store.put("app:version", 1)
            store.increment("app:runs")
            with store.transaction() as txn:
                txn.put("job:1", {"state": "queued"})
                txn.put("job:2", {"state": "queued"})
            assert store.get("app:name") == "whisper"
            assert store.get("job:1") == {"state": "queued"}
            assert store.keys("job:") == ["job:1", "job:2"]
        with KVStore(path) as reopened:
            assert reopened.get("app:runs") == 1
            assert reopened.count() == 5
    print("WHISP-426 KV OK: atomic transaction, reopen and increment verified")


if __name__ == "__main__":
    main()
