"""Idle model eviction & memory-pressure LRU (ATLAS-156).

Tracks loaded models by memory footprint and last-use time, and evicts them
when an idle TTL expires or a memory budget is exceeded. Eviction is
least-recently-used first. The manager never touches model weight files: it
only calls a caller-supplied ``unloader`` callback to free RAM/VRAM, then
forgets the model. All timestamps are caller-supplied monotonic clocks so the
behaviour is fully deterministic under test.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

# Make the project root importable when this module is run directly (the
# sealed-receipt runner executes deliverables with cwd = the file's parent).
_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.errors import AtlasError


class EvictionError(AtlasError):
    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(code="EVICTION", subsystem="EVICTION", message=message, cause=cause)


@dataclass(frozen=True)
class EvictionRecord:
    model_id: str
    reason: str
    at: float


@dataclass
class _Entry:
    model_id: str
    size_bytes: int
    last_used: float
    loaded_at: float


class EvictionManager:
    """Thread-safe LRU eviction of loaded models.

    Args:
        unloader: Callable invoked with a model_id when that model is evicted.
            It is responsible for actually freeing RAM/VRAM. If it raises, the
            model is left tracked (eviction did not complete).
        clock: Monotonic clock used for idle/age timestamps.
    """

    def __init__(
        self,
        unloader: Callable[[str], None],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._unloader = unloader
        self._clock = clock
        self._lock = threading.RLock()
        self._entries: dict[str, _Entry] = {}
        self._history: list[EvictionRecord] = []

    # -- tracking --------------------------------------------------------
    def register(self, model_id: str, size_bytes: int, now: Optional[float] = None) -> None:
        """Track a newly loaded model with its memory footprint."""
        if not isinstance(model_id, str) or not model_id:
            raise EvictionError("model_id must be a non-empty string")
        if size_bytes < 0:
            raise EvictionError("size_bytes must be >= 0")
        ts = self._clock() if now is None else now
        with self._lock:
            self._entries[model_id] = _Entry(model_id, size_bytes, ts, ts)

    def touch(self, model_id: str, now: Optional[float] = None) -> None:
        """Mark a model as recently used (LRU recency update)."""
        ts = self._clock() if now is None else now
        with self._lock:
            entry = self._entries.get(model_id)
            if entry is None:
                raise EvictionError(f"model {model_id!r} is not tracked")
            entry.last_used = ts

    def unload(self, model_id: str) -> None:
        """Forget a model that was unloaded by the caller (not via eviction)."""
        with self._lock:
            if model_id not in self._entries:
                raise EvictionError(f"model {model_id!r} is not tracked")
            del self._entries[model_id]

    # -- queries ---------------------------------------------------------
    def tracked(self) -> list[str]:
        with self._lock:
            return sorted(self._entries)

    def total_size(self) -> int:
        with self._lock:
            return sum(e.size_bytes for e in self._entries.values())

    def size_of(self, model_id: str) -> int:
        with self._lock:
            entry = self._entries.get(model_id)
            if entry is None:
                raise EvictionError(f"model {model_id!r} is not tracked")
            return entry.size_bytes

    def last_used(self, model_id: str) -> float:
        with self._lock:
            entry = self._entries.get(model_id)
            if entry is None:
                raise EvictionError(f"model {model_id!r} is not tracked")
            return entry.last_used

    def idle_models(self, ttl_seconds: float, now: Optional[float] = None) -> list[str]:
        """Models whose last use is at least ``ttl_seconds`` in the past."""
        ts = self._clock() if now is None else now
        with self._lock:
            return sorted(
                m for m, e in self._entries.items() if ts - e.last_used >= ttl_seconds
            )

    def eviction_history(self) -> list[EvictionRecord]:
        with self._lock:
            return list(self._history)

    # -- eviction --------------------------------------------------------
    def _evict(self, model_id: str, reason: str, ts: float) -> None:
        self._unloader(model_id)  # may raise -> model stays tracked
        with self._lock:
            self._entries.pop(model_id, None)
            self._history.append(EvictionRecord(model_id, reason, ts))

    def evict_lru(self, now: Optional[float] = None) -> Optional[str]:
        """Evict the single least-recently-used model. Returns its id or None."""
        ts = self._clock() if now is None else now
        with self._lock:
            if not self._entries:
                return None
            victim = min(self._entries.values(), key=lambda e: e.last_used).model_id
        self._evict(victim, "lru", ts)
        return victim

    def evict_idle(self, ttl_seconds: float, now: Optional[float] = None) -> list[str]:
        """Evict every model idle for at least ``ttl_seconds``. Returns ids."""
        ts = self._clock() if now is None else now
        victims = self.idle_models(ttl_seconds, ts)
        for model_id in victims:
            self._evict(model_id, "idle", ts)
        return victims

    def evict_to_budget(self, budget_bytes: int, now: Optional[float] = None) -> list[str]:
        """Evict LRU-first until total tracked size is within ``budget_bytes``."""
        if budget_bytes < 0:
            raise EvictionError("budget_bytes must be >= 0")
        ts = self._clock() if now is None else now
        evicted: list[str] = []
        while True:
            with self._lock:
                if not self._entries or self.total_size() <= budget_bytes:
                    break
                victim = min(self._entries.values(), key=lambda e: e.last_used).model_id
            self._evict(victim, "budget", ts)
            evicted.append(victim)
        return evicted


def _self_test() -> None:
    unloaded: list[str] = []
    clock = iter([100.0, 100.0, 100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0])
    mgr = EvictionManager(unloader=unloaded.append, clock=lambda: next(clock))

    # Register three models with distinct sizes and use times.
    mgr.register("a", 100, now=100.0)
    mgr.register("b", 200, now=101.0)
    mgr.register("c", 300, now=102.0)
    assert mgr.total_size() == 600

    # Touch "a" so it is most-recently-used; "b" becomes LRU.
    mgr.touch("a", now=103.0)
    assert mgr.evict_lru(now=104.0) == "b"
    assert unloaded == ["b"]
    assert mgr.total_size() == 400

    # Idle eviction: at now=105 with ttl 1s, "a" (last used 103) and
    # "c" (last used 102) are both idle -> both evicted.
    assert mgr.evict_idle(ttl_seconds=1.0, now=105.0) == ["a", "c"]
    assert unloaded == ["b", "a", "c"]
    assert mgr.tracked() == []

    # Budget eviction on an empty manager is a no-op.
    assert mgr.evict_to_budget(budget_bytes=200, now=106.0) == []
    assert mgr.total_size() == 0

    # Budget eviction evicts LRU-first until within budget.
    mgr.register("x", 100, now=106.0)
    mgr.register("y", 200, now=107.0)
    assert mgr.evict_to_budget(budget_bytes=250, now=107.0) == ["x"]
    assert mgr.tracked() == ["y"]
    assert mgr.total_size() == 200

    # Unloader failure leaves the model tracked.
    def failing(_m: str) -> None:
        raise RuntimeError("unload failed")

    mgr2 = EvictionManager(unloader=failing, clock=lambda: 200.0)
    mgr2.register("z", 10, now=200.0)
    try:
        mgr2.evict_lru(now=200.0)
        raise AssertionError("unloader failure must propagate")
    except RuntimeError:
        pass
    assert mgr2.tracked() == ["z"]

    print("ATLAS_156_OK")


def main() -> int:
    _self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
