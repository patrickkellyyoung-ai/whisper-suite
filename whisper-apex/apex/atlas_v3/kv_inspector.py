"""Prefix KV-cache inspector and manual flush for ATLAS v3 (APEX2-069).

``KVInspector`` sits over a prefix cache and answers the questions the APEX
Studio panel asks: which prefixes are resident, how big they are, how often
they are reused, and how much memory a flush would free. It can flush by
prefix, by idle age, or everything. A flush is refused unless the caller
passes the confirmation string ``"FLUSH"``, so an accidental click or a
stray call cannot empty the cache.

The cache itself is injected as a ``PrefixStore``: anything exposing
``entries()`` and ``drop(key)``. The inspector never reaches around it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Iterable, Protocol, Sequence

CONFIRM_TOKEN = "FLUSH"


class FlushRefusedError(PermissionError):
    """Raised when a flush is requested without the confirmation token."""


@dataclass(frozen=True)
class PrefixEntry:
    key: str
    token_count: int
    bytes_used: int
    hits: int
    last_used: float


class PrefixStore(Protocol):
    def entries(self) -> Iterable[PrefixEntry]: ...
    def drop(self, key: str) -> int: ...  # returns bytes freed


def prefix_key(tokens: Sequence[int]) -> str:
    """Stable key for a token prefix: SHA-256 over the token ids."""
    digest = hashlib.sha256()
    for tok in tokens:
        digest.update(int(tok).to_bytes(8, "little", signed=True))
    return digest.hexdigest()


@dataclass(frozen=True)
class CacheReport:
    entries: int
    total_bytes: int
    total_tokens: int
    total_hits: int
    hit_rate_pct: float  # share of prefixes reused at least once
    largest: tuple[PrefixEntry, ...]


@dataclass(frozen=True)
class FlushResult:
    dropped: int
    freed_bytes: int
    keys: tuple[str, ...]


class KVInspector:
    def __init__(self, store: PrefixStore, clock: Callable[[], float]) -> None:
        self._store = store
        self._clock = clock

    def list_entries(self) -> list[PrefixEntry]:
        """All resident prefixes, most recently used first."""
        return sorted(self._store.entries(), key=lambda e: e.last_used, reverse=True)

    def inspect(self, key: str) -> PrefixEntry | None:
        for entry in self._store.entries():
            if entry.key == key:
                return entry
        return None

    def report(self, top: int = 5) -> CacheReport:
        if top < 0:
            raise ValueError("top must be >= 0")
        entries = list(self._store.entries())
        total_bytes = sum(e.bytes_used for e in entries)
        total_tokens = sum(e.token_count for e in entries)
        total_hits = sum(e.hits for e in entries)
        reused = sum(1 for e in entries if e.hits > 0)
        rate = 100.0 * reused / len(entries) if entries else 0.0
        largest = tuple(sorted(entries, key=lambda e: e.bytes_used, reverse=True)[:top])
        return CacheReport(len(entries), total_bytes, total_tokens, total_hits, rate, largest)

    def preview_flush(self, prefix: str | None = None, idle_s: float | None = None) -> FlushResult:
        """Show what a flush would drop, without dropping anything."""
        victims = self._select(prefix, idle_s)
        return FlushResult(len(victims), sum(e.bytes_used for e in victims),
                           tuple(e.key for e in victims))

    def flush(self, confirm: str, prefix: str | None = None,
              idle_s: float | None = None) -> FlushResult:
        """Drop matching prefixes. Requires ``confirm == "FLUSH"``.

        ``prefix`` drops entries whose key starts with that string. ``idle_s``
        drops entries unused for at least that many seconds. With neither, every
        entry is dropped. Both filters together must match.
        """
        if confirm != CONFIRM_TOKEN:
            raise FlushRefusedError(f"flush needs confirm={CONFIRM_TOKEN!r}")
        victims = self._select(prefix, idle_s)
        freed = 0
        keys: list[str] = []
        for entry in victims:
            freed += self._store.drop(entry.key)
            keys.append(entry.key)
        return FlushResult(len(keys), freed, tuple(keys))

    def _select(self, prefix: str | None, idle_s: float | None) -> list[PrefixEntry]:
        if idle_s is not None and idle_s < 0:
            raise ValueError("idle_s must be >= 0")
        now = self._clock()
        chosen = []
        for entry in self._store.entries():
            if prefix is not None and not entry.key.startswith(prefix):
                continue
            if idle_s is not None and (now - entry.last_used) < idle_s:
                continue
            chosen.append(entry)
        return chosen
