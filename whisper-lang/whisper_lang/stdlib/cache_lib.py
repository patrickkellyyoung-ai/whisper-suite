"""Thread-safe JSON-value LRU cache with optional durable SQLite TTL storage."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import math
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path

__all__ = ["Cache", "LRUCache", "CacheError", "get", "set"]


class CacheError(Exception):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def _key(value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise CacheError("INVALID_KEY", "cache key must be a nonempty string")


def _finite(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise CacheError("INVALID_INPUT", f"{name} must be a finite number")


def _invalid_constant(value: str):
    raise CacheError("CORRUPT_CACHE", f"stored JSON contains nonfinite constant {value}")


class Cache:
    """SQLite-backed LRU semantics in memory or on disk, with absolute TTL deadlines.

    JSON snapshots prevent callers from mutating stored values through aliases.
    Access order is a transactional sequence shared by all open instances.
    Persistent instances must agree on capacity; expiration uses wall-clock time
    so deadlines survive reopening. A cache miss returns the supplied default.
    """

    def __init__(self, max_size: int = 128, *, db_path: Path | str | None = None,
                 clock: Callable[[], float] = time.time):
        if isinstance(max_size, bool) or not isinstance(max_size, int) or max_size < 1:
            raise CacheError("INVALID_INPUT", "max_size must be a positive integer")
        if not callable(clock):
            raise CacheError("INVALID_INPUT", "clock must be callable")
        self.max_size = max_size
        self._clock = clock
        self._lock = threading.RLock()
        self._closed = False
        self._db = sqlite3.connect(":memory:" if db_path is None else str(db_path),
                                   timeout=10, check_same_thread=False, isolation_level="IMMEDIATE")
        ready = False
        try:
            if db_path is not None:
                self._db.execute("PRAGMA journal_mode=WAL")
            with self._db:
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS whisper_cache_meta "
                    "(id INTEGER PRIMARY KEY CHECK(id=1), seq INTEGER NOT NULL, capacity INTEGER NOT NULL)"
                )
                self._db.execute(
                    "CREATE TABLE IF NOT EXISTS whisper_cache_entries "
                    "(key TEXT PRIMARY KEY, value_json TEXT NOT NULL, expires_at REAL, access_seq INTEGER NOT NULL)"
                )
                self._db.execute("INSERT OR IGNORE INTO whisper_cache_meta VALUES (1,0,?)", (max_size,))
                if self._db.execute("SELECT capacity FROM whisper_cache_meta WHERE id=1").fetchone()[0] != max_size:
                    raise CacheError("CAPACITY_MISMATCH", "persistent cache instances must use the same max_size")
            ready = True
        finally:
            if not ready:
                self._db.close()

    def _open(self) -> None:
        if self._closed:
            raise CacheError("CACHE_CLOSED", "cache is closed")

    def _now(self) -> float:
        now = self._clock()
        _finite("clock", now)
        return now

    def _purge(self, now: float) -> None:
        self._db.execute("DELETE FROM whisper_cache_entries WHERE expires_at IS NOT NULL AND expires_at<=?",
                         (now,))

    def _tick(self) -> int:
        self._db.execute("UPDATE whisper_cache_meta SET seq=seq+1 WHERE id=1")
        return self._db.execute("SELECT seq FROM whisper_cache_meta WHERE id=1").fetchone()[0]

    def get(self, key: str, default: object = None) -> object:
        _key(key)
        with self._lock:
            self._open()
            now = self._now()
            with self._db:
                self._purge(now)
                row = self._db.execute("SELECT value_json FROM whisper_cache_entries WHERE key=?", (key,)).fetchone()
                if row is None:
                    return default
                try:
                    value = json.loads(row[0], parse_constant=_invalid_constant)
                except json.JSONDecodeError as error:
                    raise CacheError("CORRUPT_CACHE", f"stored JSON for {key!r} is invalid") from error
                self._db.execute("UPDATE whisper_cache_entries SET access_seq=? WHERE key=?", (self._tick(), key))
                return value

    def set(self, key: str, value: object, ttl: float | None = None) -> None:
        _key(key)
        if ttl is not None:
            _finite("ttl", ttl)
            if ttl < 0:
                raise CacheError("INVALID_TTL", "ttl cannot be negative")
        try:
            payload = json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise CacheError("INVALID_VALUE", "cache values must be finite JSON-serializable data") from error
        with self._lock:
            self._open()
            now = self._now()
            expires = None if ttl is None else now + ttl
            if expires is not None:
                _finite("expiration deadline", expires)
            with self._db:
                self._purge(now)
                self._db.execute(
                    "INSERT INTO whisper_cache_entries VALUES (?,?,?,?) "
                    "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, "
                    "expires_at=excluded.expires_at,access_seq=excluded.access_seq",
                    (key, payload, expires, self._tick()),
                )
                self._purge(now)
                excess = self._db.execute("SELECT count(*) FROM whisper_cache_entries").fetchone()[0] - self.max_size
                if excess > 0:
                    self._db.execute(
                        "DELETE FROM whisper_cache_entries WHERE key IN "
                        "(SELECT key FROM whisper_cache_entries ORDER BY access_seq LIMIT ?)", (excess,)
                    )

    def delete(self, key: str) -> bool:
        _key(key)
        with self._lock:
            self._open()
            with self._db:
                self._purge(self._now())
                return self._db.execute("DELETE FROM whisper_cache_entries WHERE key=?", (key,)).rowcount == 1

    def clear(self) -> None:
        with self._lock:
            self._open()
            with self._db:
                self._db.execute("DELETE FROM whisper_cache_entries")

    @property
    def size(self) -> int:
        with self._lock:
            self._open()
            with self._db:
                self._purge(self._now())
                return self._db.execute("SELECT count(*) FROM whisper_cache_entries").fetchone()[0]

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._db.close()

    def __enter__(self) -> Cache:
        with self._lock:
            self._open()
        return self

    def __exit__(self, *args) -> None:
        self.close()


LRUCache = Cache
_DEFAULT: Cache | None = None
_DEFAULT_LOCK = threading.Lock()


def _default() -> Cache:
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is None:
            _DEFAULT = Cache()
        return _DEFAULT


def get(key: str, default: object = None) -> object:
    return _default().get(key, default)


def set(key: str, value: object, ttl: float | None = None) -> None:
    _default().set(key, value, ttl)


def main() -> int:
    import pytest

    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v02" / "test_whisp_318_cache.py"), "-q"])
    if result == 0:
        print("WHISP_318_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
