"""Idle buffer-trim saver: release pooled GPU buffers after a period without use.

User code cannot put a GPU into a low-power state; that is the driver's job. What it can
control is how much VRAM its own pools keep allocated while idle. IdleVramSaver manages a
set of named buffer pools. Each pool has a factory (allocates its buffers) and a release
step (destroys them). Every use marks the pool active. When a pool has been idle for
`idle_seconds`, `sweep()` releases it. The next use re-allocates it through the factory.

Deliverable: whisper_atlas/atlas/native/perf/idle_vram_saver.py
"""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class Pool:
    name: str
    factory: Callable[[], Any]
    release: Callable[[Any], None]
    buffers: Optional[Any] = None
    last_used: float = 0.0
    allocations: int = 0
    releases: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


class IdleVramSaver:
    def __init__(self, idle_seconds: float, *, clock: Callable[[], float] = time.monotonic):
        if idle_seconds < 0:
            raise ValueError("idle_seconds must be non-negative")
        self.idle_seconds = idle_seconds
        self._clock = clock
        self._pools: dict[str, Pool] = {}

    def register(self, name: str, factory: Callable[[], Any], release: Callable[[Any], None]) -> None:
        if name in self._pools:
            raise ValueError(f"pool {name!r} already registered")
        self._pools[name] = Pool(name, factory, release)

    def _pool(self, name: str) -> Pool:
        if name not in self._pools:
            raise KeyError(f"unknown pool {name!r}")
        return self._pools[name]

    def acquire(self, name: str) -> Any:
        """Return the pool's buffers, allocating them if they were released."""
        pool = self._pool(name)
        with pool._lock:
            if pool.buffers is None:
                pool.buffers = pool.factory()
                pool.allocations += 1
            pool.last_used = self._clock()
            return pool.buffers

    def touch(self, name: str) -> None:
        pool = self._pool(name)
        with pool._lock:
            if pool.buffers is not None:
                pool.last_used = self._clock()

    def is_resident(self, name: str) -> bool:
        return self._pool(name).buffers is not None

    def sweep(self) -> list[str]:
        """Release every resident pool idle for at least idle_seconds. Returns released names."""
        now = self._clock()
        released = []
        for name, pool in self._pools.items():
            with pool._lock:
                if pool.buffers is None:
                    continue
                if now - pool.last_used >= self.idle_seconds:
                    pool.release(pool.buffers)
                    pool.buffers = None
                    pool.releases += 1
                    released.append(name)
        return released

    def stats(self, name: str) -> dict:
        p = self._pool(name)
        return {"resident": p.buffers is not None, "allocations": p.allocations, "releases": p.releases}


def main() -> int:
    """Self-check: a pool is released after idling and re-allocated on next use."""
    now = [0.0]
    freed = []
    saver = IdleVramSaver(idle_seconds=10.0, clock=lambda: now[0])
    saver.register("kv", factory=lambda: {"bytes": 1024}, release=lambda b: freed.append(b))
    saver.acquire("kv")
    now[0] = 5.0
    assert saver.sweep() == []
    now[0] = 12.0
    assert saver.sweep() == ["kv"] and not saver.is_resident("kv") and len(freed) == 1
    saver.acquire("kv")
    assert saver.is_resident("kv") and saver.stats("kv")["allocations"] == 2
    print("IDLE_VRAM_SAVER_SELFTEST: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
