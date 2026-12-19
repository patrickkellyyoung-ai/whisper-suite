"""Memory + disk response cache for Whisper AI calls (``@ai_cache``).

Prompting a model is slow, costs money and is non-deterministic.  During
development, tests and CI we want the same prompt to return the same answer
every time, across processes.  This module provides a small, dependency-free
two-tier cache:

* an in-process memory tier keyed by a SHA-256 of the request, and
* an on-disk tier (one JSON document per entry) so separate runs and separate
  test processes reuse the stored answer.

Features
--------
* Canonical, collision-resistant keys: the request is normalised to sorted
  JSON before hashing, so ``{"a": 1, "b": 2}`` and ``{"b": 2, "a": 1}`` share
  one entry while ``temperature=0`` and ``temperature=0.0`` are distinguished
  from each other only when they really differ semantically.
* TTL expiry, LRU eviction with a configurable entry cap.
* Atomic writes (temp file + ``os.replace``) so a killed process can never
  leave a half-written entry behind; corrupt files are ignored and deleted.
* Thread-safe, with hit/miss/eviction counters.
* :func:`ai_cache` decorator for arbitrary deterministic functions, plus a
  :meth:`AiCache.call` helper that memoises a producer callable.

Environment
-----------
``WHISPER_AI_CACHE``
    ``off``/``0``/``false`` disables the cache entirely (pass-through).
``WHISPER_AI_CACHE_DIR``
    Overrides the default on-disk directory.

Example
-------
>>> cache = AiCache(directory=None)          # memory only
>>> key = cache.key("hi", model="mock")
>>> cache.get(key) is None
True
>>> cache.put(key, "hello")
>>> cache.get(key)
'hello'
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

__all__ = [
    "PASS_TOKEN",
    "CacheEntry",
    "CacheStats",
    "AiCache",
    "default_cache",
    "make_key",
    "ai_cache",
]

PASS_TOKEN = "WHISP-349 PASS"

DEFAULT_MAX_ENTRIES = 256
DEFAULT_DIRNAME = ".whisper_ai_cache"
ENV_ENABLED = "WHISPER_AI_CACHE"
ENV_DIR = "WHISPER_AI_CACHE_DIR"

_DISABLED_VALUES = {"off", "0", "false", "no", "disabled"}


# --------------------------------------------------------------------- keys
def _canonical(value: Any) -> str:
    """Stable JSON rendering used for hashing.

    Falls back to ``repr`` for objects JSON cannot represent so that a key can
    always be produced.
    """
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), default=repr)
    except (TypeError, ValueError):
        return repr(value)


def make_key(*parts: Any) -> str:
    """Build a deterministic hex key from arbitrary request parts.

    Each part is canonicalised separately and joined with a length prefix, so
    ``make_key("ab", "c")`` can never collide with ``make_key("a", "bc")``.
    """
    chunks = []
    for part in parts:
        rendered = _canonical(part)
        chunks.append(f"{len(rendered)}:{rendered}")
    digest = hashlib.sha256("|".join(chunks).encode("utf-8")).hexdigest()
    return digest


@dataclass(frozen=True)
class CacheEntry:
    """A cached value with its provenance."""

    key: str
    value: Any
    created_at: float
    expires_at: Optional[float] = None
    meta: Mapping[str, Any] = field(default_factory=dict)

    def is_expired(self, now: Optional[float] = None) -> bool:
        if self.expires_at is None:
            return False
        moment = time.time() if now is None else now
        return moment >= self.expires_at

    def to_json(self) -> str:
        return json.dumps(
            {
                "key": self.key,
                "value": self.value,
                "created_at": self.created_at,
                "expires_at": self.expires_at,
                "meta": dict(self.meta),
            },
            sort_keys=True,
            ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, blob: str) -> "CacheEntry":
        data = json.loads(blob)
        if not isinstance(data, dict) or "key" not in data or "value" not in data:
            raise ValueError("not a cache entry")
        expires = data.get("expires_at")
        return cls(
            key=str(data["key"]),
            value=data["value"],
            created_at=float(data.get("created_at", 0.0)),
            expires_at=None if expires is None else float(expires),
            meta=dict(data.get("meta") or {}),
        )


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    writes: int = 0
    evictions: int = 0
    expirations: int = 0
    corrupt: int = 0

    @property
    def lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return 0.0 if not self.lookups else self.hits / self.lookups

    def as_dict(self) -> Dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
            "evictions": self.evictions,
            "expirations": self.expirations,
            "corrupt": self.corrupt,
            "hit_rate": round(self.hit_rate, 4),
        }


class AiCache:
    """Two-tier cache for AI responses.

    Parameters
    ----------
    directory:
        Disk directory.  ``None`` keeps the cache memory-only.  The directory
        is created on first write.
    max_entries:
        Cap on stored entries; the least recently written entry is evicted
        when the cap is exceeded.  ``None`` disables eviction.
    ttl:
        Default lifetime in seconds for entries written without an explicit
        ``ttl``.  ``None`` means entries never expire.
    enabled:
        When false every operation is a no-op miss and :meth:`put` ignores
        writes, which keeps call sites free of conditionals in CI.
    """

    def __init__(
        self,
        directory: Optional[os.PathLike | str] = None,
        *,
        max_entries: Optional[int] = DEFAULT_MAX_ENTRIES,
        ttl: Optional[float] = None,
        enabled: bool = True,
    ) -> None:
        if max_entries is not None and max_entries < 1:
            raise ValueError("max_entries must be >= 1 or None")
        if ttl is not None and ttl <= 0:
            raise ValueError("ttl must be positive or None")
        self.directory = Path(directory).resolve() if directory is not None else None
        self.max_entries = max_entries
        self.ttl = ttl
        self.enabled = bool(enabled)
        self.stats = CacheStats()
        self._lock = threading.RLock()
        self._memory: Dict[str, CacheEntry] = {}
        self._order: List[str] = []

    # -- helpers -----------------------------------------------------------
    def key(self, prompt: str, *, model: str = "mock", provider: str = "local",
            **params: Any) -> str:
        """Public key builder mirroring the cache's own addressing scheme."""
        return make_key({"prompt": prompt, "model": model, "provider": provider,
                         "params": params})

    def _path(self, key: str) -> Optional[Path]:
        if self.directory is None:
            return None
        return self.directory / f"{key}.json"

    def _touch(self, key: str) -> None:
        with self._lock:
            if key in self._order:
                self._order.remove(key)
            self._order.append(key)

    def _read_disk(self, key: str) -> Optional[CacheEntry]:
        path = self._path(key)
        if path is None or not path.exists():
            return None
        try:
            entry = CacheEntry.from_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            self.stats.corrupt += 1
            try:
                path.unlink()
            except OSError:
                pass
            return None
        return entry

    def _write_disk(self, entry: CacheEntry) -> None:
        path = self._path(entry.key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, tmp_name = tempfile.mkstemp(
            prefix=".tmp-", suffix=".json", dir=str(path.parent)
        )
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(entry.to_json())
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def _disk_entries(self) -> List[Tuple[float, Path]]:
        if self.directory is None or not self.directory.exists():
            return []
        found = []
        for path in self.directory.glob("*.json"):
            try:
                found.append((path.stat().st_mtime, path))
            except OSError:
                continue
        found.sort()
        return found

    def _evict(self) -> None:
        if self.max_entries is None:
            return
        while True:
            with self._lock:
                excess_memory = len(self._order) - self.max_entries
            files = self._disk_entries()
            excess_disk = len(files) - self.max_entries if self.directory else 0
            if excess_memory <= 0 and excess_disk <= 0:
                return
            if excess_memory > 0:
                with self._lock:
                    victim = self._order.pop(0)
                    self._memory.pop(victim, None)
                self.stats.evictions += 1
                path = self._path(victim)
                if path is not None:
                    try:
                        path.unlink()
                    except OSError:
                        pass
                continue
            victim_path = files[0][1]
            try:
                victim_path.unlink()
            except OSError:
                return
            self.stats.evictions += 1

    # -- public API --------------------------------------------------------
    def get(self, key: str) -> Any:
        """Return the cached value or ``None``."""
        if not self.enabled:
            return None
        with self._lock:
            entry = self._memory.get(key)
        if entry is None:
            entry = self._read_disk(key)
            if entry is not None:
                with self._lock:
                    self._memory[key] = entry
        if entry is None:
            self.stats.misses += 1
            return None
        if entry.is_expired():
            self.delete(key)
            self.stats.expirations += 1
            self.stats.misses += 1
            return None
        self._touch(key)
        self.stats.hits += 1
        return entry.value

    def get_entry(self, key: str) -> Optional[CacheEntry]:
        """Like :meth:`get` but returns the full entry (metadata included)."""
        if not self.enabled:
            return None
        with self._lock:
            entry = self._memory.get(key)
        if entry is None:
            entry = self._read_disk(key)
        if entry is None or entry.is_expired():
            return None
        return entry

    def put(
        self,
        key: str,
        value: Any,
        *,
        ttl: Optional[float] = None,
        meta: Optional[Mapping[str, Any]] = None,
    ) -> CacheEntry:
        """Store ``value`` and return the entry that was written."""
        lifetime = self.ttl if ttl is None else ttl
        now = time.time()
        entry = CacheEntry(
            key=key,
            value=value,
            created_at=now,
            expires_at=None if lifetime is None else now + lifetime,
            meta=dict(meta or {}),
        )
        if not self.enabled:
            return entry
        with self._lock:
            self._memory[key] = entry
        self._write_disk(entry)
        self._touch(key)
        self.stats.writes += 1
        self._evict()
        return entry

    def call(self, key: str, producer: Callable[[], Any], *,
             ttl: Optional[float] = None) -> Any:
        """Return the cached value for ``key``, computing it on a miss."""
        cached = self.get(key)
        if cached is not None:
            return cached
        value = producer()
        if value is not None:
            self.put(key, value, ttl=ttl)
        return value

    def delete(self, key: str) -> bool:
        removed = False
        with self._lock:
            self._memory.pop(key, None)
            if key in self._order:
                self._order.remove(key)
        path = self._path(key)
        if path is not None:
            try:
                path.unlink()
                removed = True
            except FileNotFoundError:
                pass
            except OSError:
                pass
        return removed

    def clear(self) -> int:
        """Drop every entry in both tiers; returns how many disk files went."""
        count = 0
        with self._lock:
            self._memory.clear()
            self._order.clear()
        for _, path in self._disk_entries():
            try:
                path.unlink()
                count += 1
            except OSError:
                pass
        return count

    def prune(self) -> int:
        """Remove expired entries; returns the number removed."""
        now = time.time()
        removed = 0
        for key, entry in list(self._memory.items()):
            if entry.is_expired(now):
                self.delete(key)
                removed += 1
                self.stats.expirations += 1
        for _, path in self._disk_entries():
            try:
                entry = CacheEntry.from_json(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                continue
            if entry.is_expired(now):
                try:
                    path.unlink()
                    removed += 1
                    self.stats.expirations += 1
                except OSError:
                    pass
        return removed

    def keys(self) -> List[str]:
        """Keys currently held in memory, least recent last."""
        with self._lock:
            return list(self._order)

    def __len__(self) -> int:
        with self._lock:
            return len(self._memory)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and self.get(key) is not None

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        where = "memory" if self.directory is None else str(self.directory)
        return f"AiCache({where}, entries={len(self)}, enabled={self.enabled})"


_DEFAULT_LOCK = threading.Lock()
_DEFAULT_CACHE: Optional[AiCache] = None


def _env_enabled() -> bool:
    raw = os.environ.get(ENV_ENABLED, "").strip().lower()
    return raw not in _DISABLED_VALUES


def _env_directory() -> Optional[Path]:
    raw = os.environ.get(ENV_DIR)
    if raw:
        return Path(raw)
    return None


def default_cache() -> AiCache:
    """Process-wide cache configured from the environment."""
    global _DEFAULT_CACHE
    with _DEFAULT_LOCK:
        if _DEFAULT_CACHE is None:
            _DEFAULT_CACHE = AiCache(
                _env_directory(),
                enabled=_env_enabled(),
                ttl=None,
            )
        return _DEFAULT_CACHE


def reset_default_cache() -> None:
    """Drop the process-wide instance (used by tests)."""
    global _DEFAULT_CACHE
    with _DEFAULT_LOCK:
        _DEFAULT_CACHE = None


def ai_cache(
    _fn: Optional[Callable[..., Any]] = None,
    *,
    cache: Optional[AiCache] = None,
    ttl: Optional[float] = None,
    key_prefix: str = "",
) -> Callable[..., Any]:
    """Memoise a function's return value in an :class:`AiCache`.

    Usable bare (``@ai_cache``) or configured (``@ai_cache(ttl=60)``).  The key
    covers the function's qualified name plus its pickled-free canonical
    arguments, so different arguments never share an entry.
    """

    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            store = cache if cache is not None else default_cache()
            if not store.enabled:
                return fn(*args, **kwargs)
            key = make_key(
                {"fn": f"{fn.__module__}.{getattr(fn, '__qualname__', fn.__name__)}",
                 "prefix": key_prefix},
                {"args": args, "kwargs": kwargs},
            )
            hit = store.get(key)
            if hit is not None:
                return hit
            value = fn(*args, **kwargs)
            if value is not None:
                store.put(key, value, ttl=ttl)
            return value

        wrapper.cache = cache if cache is not None else default_cache()  # type: ignore[attr-defined]
        return wrapper

    if _fn is not None:
        return decorate(_fn)
    return decorate


def warm(entries: Iterable[Tuple[str, Any]], cache: Optional[AiCache] = None) -> int:
    """Seed a cache from ``(key, value)`` pairs; returns how many were stored."""
    store = cache if cache is not None else default_cache()
    written = 0
    for key, value in entries:
        store.put(key, value)
        written += 1
    return written


def main(argv: Optional[List[str]] = None) -> int:
    """Demo: exercise both tiers and print the observed behaviour."""
    with tempfile.TemporaryDirectory() as tmp:
        cache = AiCache(tmp, max_entries=8)
        key = cache.key("summarise this", model="mock", temperature=0)
        print("key:", key[:16], "...")
        print("initial:", cache.get(key))
        cache.put(key, {"text": "cached answer", "tokens": 12})
        print("after put:", cache.get(key))

        other = AiCache(tmp)          # fresh instance, same directory
        print("cross-instance:", other.get(key))

        calls = {"n": 0}

        @ai_cache(cache=cache)
        def expensive(prompt: str) -> str:
            calls["n"] += 1
            return prompt.upper()

        print("decorated:", expensive("hello"), expensive("hello"), expensive("bye"))
        print("producer calls:", calls["n"])

        short = AiCache(tmp, ttl=0.001)
        short.put("k", "v")
        print("ttl expired immediately:", short.get("k") is None)
        print("stats:", cache.stats.as_dict())
        print("pruned:", short.prune(), "entries:", len(short))
        assert cache.get(key) == {"text": "cached answer", "tokens": 12}
        assert calls["n"] == 2
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
