"""Multi-model resident LRU cache (ATLAS3-141).

Keeps several models loaded at once (for example the fast 4B and the 9B) under
a byte budget. Loads are on demand. When a new model does not fit, the least
recently used idle model is unloaded first.

* ``acquire(name)`` returns the loaded model and pins it (refcount +1). Pinned
  models are never evicted.
* ``release(name)`` drops one pin.
* A model whose size exceeds the whole budget is refused.
* If every resident model is pinned and the new one does not fit, the call
  raises ``CacheFull`` rather than evicting a model in use.
* ``unload`` is called on each evicted model, so GPU memory is actually freed.

The loader is ``loader(name) -> (model, size_bytes)``. The cache is safe to
share across threads.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


class CacheFull(RuntimeError):
    """Raised when a model cannot fit because every resident model is pinned."""


class CacheError(ValueError):
    """Raised for invalid budgets, sizes or release calls."""


@dataclass
class _Entry:
    model: Any
    size: int
    pins: int = 0


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    loads: int = 0
    evicted: list = field(default_factory=list)


class ResidentModelCache:
    def __init__(self, budget_bytes: int,
                 loader: Callable[[str], tuple[Any, int]],
                 unload: Optional[Callable[[str, Any], None]] = None):
        if budget_bytes <= 0:
            raise CacheError("budget_bytes must be positive")
        self.budget = int(budget_bytes)
        self._loader = loader
        self._unload = unload
        self._lock = threading.RLock()
        self._entries: "OrderedDict[str, _Entry]" = OrderedDict()   # LRU order: oldest first
        self.stats = CacheStats()

    # ---- inspection -----------------------------------------------------------------
    @property
    def used(self) -> int:
        with self._lock:
            return sum(e.size for e in self._entries.values())

    def resident(self) -> list[str]:
        with self._lock:
            return list(self._entries.keys())

    def is_resident(self, name: str) -> bool:
        with self._lock:
            return name in self._entries

    def pins(self, name: str) -> int:
        with self._lock:
            return self._entries[name].pins if name in self._entries else 0

    # ---- core -------------------------------------------------------------------------
    def acquire(self, name: str) -> Any:
        with self._lock:
            if name in self._entries:
                self.stats.hits += 1
                entry = self._entries[name]
                self._entries.move_to_end(name)
                entry.pins += 1
                return entry.model
            self.stats.misses += 1
            model, size = self._loader(name)
            size = int(size)
            self.stats.loads += 1
            # A freshly loaded model that cannot be admitted is unloaded, so its memory is freed.
            try:
                if size <= 0:
                    raise CacheError(f"model {name!r} reported a non-positive size")
                if size > self.budget:
                    raise CacheError(f"model {name!r} ({size} B) is larger than the budget "
                                     f"({self.budget} B)")
                self._make_room(size, incoming=name)
            except BaseException:
                if self._unload is not None:
                    self._unload(name, model)
                raise
            self._entries[name] = _Entry(model=model, size=size, pins=1)
            return model

    def release(self, name: str) -> None:
        with self._lock:
            if name not in self._entries or self._entries[name].pins == 0:
                raise CacheError(f"release of {name!r} without a matching acquire")
            self._entries[name].pins -= 1

    def evict(self, name: str) -> bool:
        """Explicitly unload an idle model. Returns False if it is absent or pinned."""
        with self._lock:
            entry = self._entries.get(name)
            if entry is None or entry.pins > 0:
                return False
            self._drop(name, entry)
            return True

    # ---- internals ---------------------------------------------------------------------
    def _make_room(self, size: int, incoming: str) -> None:
        pinned = sum(e.size for e in self._entries.values() if e.pins > 0)
        if pinned + size > self.budget:
            # Refuse before evicting anything, so no idle model is lost for nothing.
            raise CacheFull(f"cannot fit {incoming!r}: pinned models hold {pinned} B of "
                            f"{self.budget} B")
        while self.used + size > self.budget:
            victim = next((n for n, e in self._entries.items() if e.pins == 0), None)
            if victim is None:
                raise CacheFull(f"cannot fit {incoming!r}: every resident model is in use")
            self._drop(victim, self._entries[victim])

    def _drop(self, name: str, entry: _Entry) -> None:
        del self._entries[name]
        self.stats.evictions += 1
        self.stats.evicted.append(name)
        if self._unload is not None:
            self._unload(name, entry.model)
