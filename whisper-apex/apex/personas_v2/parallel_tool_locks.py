"""Multi-persona parallel tool execution lock manager (APEX2-022, Pillar 1).

When several personas run tools in parallel (one writes a file,
another reads the same file, a third wants to write it too), the
studio needs resource locks with cross-persona fairness:

* exclusive (``x``) locks for writers, shared (``s``) locks for
  readers — writers exclude everyone, readers coexist;
* per-resource queues with FIFO fairness (a queued writer blocks
  later readers so writers don't starve);
* a global wait-for graph with cycle detection: a request that
  would close a deadlock cycle is refused immediately with the
  cycle named, instead of hanging both personas;
* timeouts on acquisition, re-entrant ownership per persona, and
  TTL leases so a crashed persona's lock is reaped rather than
  wedging the room;
* ``run_parallel_tools()`` — run persona tool calls concurrently,
  each under its resource lock, returning per-call results/errors.

Locking is process-local (threading), matching the event bus.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

TOKEN = "APEX2-022_OK"


class ToolLockError(RuntimeError):
    pass


class LockTimeoutError(ToolLockError):
    pass


class DeadlockError(ToolLockError):
    def __init__(self, cycle: Sequence[str]):
        self.cycle = tuple(cycle)
        super().__init__("deadlock cycle detected: " + " -> ".join(self.cycle))


@dataclass
class _LockRequest:
    persona_id: str
    mode: str                      # "x" | "s"
    event: threading.Event = field(default_factory=threading.Event)
    granted: bool = False
    expires_at: float = 0.0


@dataclass
class _ResourceState:
    holders: dict = field(default_factory=dict)      # persona -> (mode, count, expires_at)
    queue: list = field(default_factory=list)        # _LockRequest, FIFO


class ToolLockManager:
    def __init__(self, *, lease_ttl: float = 30.0, clock: Callable[[], float] = time.time):
        if lease_ttl <= 0:
            raise ToolLockError("lease_ttl must be > 0")
        self.lease_ttl = float(lease_ttl)
        self._clock = clock
        self._cond = threading.Condition()
        self._resources: dict[str, _ResourceState] = {}
        self._waits_for: dict[str, set[str]] = {}    # persona -> personas it waits on

    # -- internal helpers (cond held) -------------------------------------------
    def _state(self, resource: str) -> _ResourceState:
        return self._resources.setdefault(resource, _ResourceState())

    def _reap_expired_locked(self) -> None:
        now = self._clock()
        changed = False
        for state in self._resources.values():
            expired = [pid for pid, (_m, _c, exp) in state.holders.items() if exp <= now]
            for pid in expired:
                del state.holders[pid]
                self._waits_for.pop(pid, None)
                changed = True
        if changed:
            self._drain_locked()

    def _can_grant_locked(self, state: _ResourceState, persona_id: str, mode: str) -> bool:
        held = state.holders.get(persona_id)
        if held is not None:
            return True  # re-entrant (mode escalation checked by caller)
        if mode == "s":
            # readers coexist unless a writer holds or waits (fairness)
            if any(m == "x" for m, _c, _e in state.holders.values()):
                return False
            if any(req.mode == "x" for req in state.queue):
                return False
            return True
        return not state.holders

    def _grant_locked(self, state: _ResourceState, persona_id: str, mode: str) -> None:
        now = self._clock()
        existing = state.holders.get(persona_id)
        if existing is not None:
            _m, count, _e = existing
            state.holders[persona_id] = (mode, count + 1, now + self.lease_ttl)
        else:
            state.holders[persona_id] = (mode, 1, now + self.lease_ttl)
        self._waits_for.pop(persona_id, None)

    def _drain_locked(self) -> None:
        for state in self._resources.values():
            while state.queue:
                head = state.queue[0]
                if not self._can_grant_locked(state, head.persona_id, head.mode):
                    break
                state.queue.pop(0)
                self._grant_locked(state, head.persona_id, head.mode)
                head.granted = True
                head.event.set()

    def _find_cycle_locked(self, start: str) -> list[str] | None:
        """DFS the wait-for graph from `start`; return cycle path incl. start."""
        stack = [start]
        visited: dict[str, bool] = {}

        def dfs(node: str) -> list[str] | None:
            visited[node] = True
            stack.append(node)
            for nxt in sorted(self._waits_for.get(node, ())):
                if nxt in stack:
                    idx = stack.index(nxt)
                    return stack[idx:] + [nxt]
                if not visited.get(nxt):
                    found = dfs(nxt)
                    if found:
                        return found
            stack.pop()
            return None

        return dfs(start)

    # -- acquire / release --------------------------------------------------------
    def acquire(self, resource: str, persona_id: str, mode: str = "x",
                timeout: float | None = None) -> None:
        if mode not in ("x", "s"):
            raise ToolLockError(f"mode must be 'x' or 's', got {mode!r}")
        if not str(resource or "").strip() or not str(persona_id or "").strip():
            raise ToolLockError("resource and persona_id must be non-empty")
        if timeout is not None and timeout < 0:
            raise ToolLockError("timeout must be >= 0 or None")
        deadline = None if timeout is None else time.monotonic() + timeout
        request = _LockRequest(persona_id=persona_id, mode=mode)
        with self._cond:
            self._reap_expired_locked()
            state = self._state(resource)
            held = state.holders.get(persona_id)
            if held is not None and held[0] == "s" and mode == "x":
                if len(state.holders) > 1 or state.queue:
                    raise ToolLockError(
                        f"{persona_id!r} cannot escalate shared->exclusive on "
                        f"{resource!r} while others hold or wait")
            if self._can_grant_locked(state, persona_id, mode):
                self._grant_locked(state, persona_id, mode)
                return
            # Deadlock check: if everyone we would wait on (transitively)
            # waits back on us, refuse instead of hanging.
            blockers = set(state.holders) - {persona_id}
            if mode == "s":
                blockers |= {r.persona_id for r in state.queue if r.mode == "x"}
            self._waits_for[persona_id] = set(blockers)
            cycle = self._find_cycle_locked(persona_id)
            if cycle is not None:
                self._waits_for.pop(persona_id, None)
                raise DeadlockError(cycle)
            state.queue.append(request)
        # Wait outside the condition lock on our own event.
        while True:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            if request.event.wait(remaining):
                return
            with self._cond:
                if request.granted:
                    return
                if deadline is not None and time.monotonic() >= deadline:
                    if request in state.queue:
                        state.queue.remove(request)
                    self._waits_for.pop(persona_id, None)
                    self._drain_locked()
                    self._cond.notify_all()
                    raise LockTimeoutError(
                        f"{persona_id!r} timed out acquiring {mode} lock on {resource!r}")
                # loop: spurious wakeup or reaped holders may free us
                self._reap_expired_locked()
                if persona_id not in state.holders and request not in state.queue:
                    state.queue.append(request)
                self._drain_locked()
                if request.granted:
                    return

    def release(self, resource: str, persona_id: str) -> None:
        with self._cond:
            state = self._resources.get(resource)
            if state is None or persona_id not in state.holders:
                raise ToolLockError(f"{persona_id!r} does not hold {resource!r}")
            mode, count, expires = state.holders[persona_id]
            if count <= 1:
                del state.holders[persona_id]
            else:
                state.holders[persona_id] = (mode, count - 1, expires)
            self._drain_locked()
            self._cond.notify_all()

    def release_all(self, persona_id: str) -> int:
        released = 0
        with self._cond:
            for resource, state in list(self._resources.items()):
                held = state.holders.pop(persona_id, None)
                if held is not None:
                    released += held[1]
            self._waits_for.pop(persona_id, None)
            self._drain_locked()
            self._cond.notify_all()
        return released

    @contextmanager
    def locked(self, resource: str, persona_id: str, mode: str = "x",
               timeout: float | None = None):
        self.acquire(resource, persona_id, mode, timeout)
        try:
            yield
        finally:
            self.release(resource, persona_id)

    # -- introspection --------------------------------------------------------------
    def holders(self, resource: str) -> dict:
        with self._cond:
            self._reap_expired_locked()
            state = self._resources.get(resource)
            if state is None:
                return {}
            return {pid: {"mode": m, "count": c, "expires_at": e}
                    for pid, (m, c, e) in state.holders.items()}

    def waiting(self, resource: str) -> list[dict]:
        with self._cond:
            state = self._resources.get(resource)
            if state is None:
                return []
            return [{"persona_id": r.persona_id, "mode": r.mode} for r in state.queue]

    def is_locked(self, resource: str) -> bool:
        return bool(self.holders(resource))


@dataclass
class ToolCallResult:
    persona_id: str
    resource: str
    mode: str
    ok: bool
    result: object = None
    error: str | None = None

    def to_dict(self) -> dict:
        return {"persona_id": self.persona_id, "resource": self.resource,
                "mode": self.mode, "ok": self.ok,
                "result": self.result, "error": self.error}


def run_parallel_tools(manager: ToolLockManager,
                       calls: Sequence[tuple[str, str, str, Callable[[], object]]],
                       *, timeout: float | None = 10.0,
                       max_workers: int = 8) -> list[ToolCallResult]:
    """Run (persona, resource, mode, fn) calls in parallel under locks.

    Results are returned in call order; a failing call records its
    error string instead of sinking the batch.
    """
    results: list[ToolCallResult | None] = [None] * len(calls)

    def run_one(idx: int, call) -> None:
        persona_id, resource, mode, fn = call
        try:
            with manager.locked(resource, persona_id, mode, timeout):
                value = fn()
            results[idx] = ToolCallResult(persona_id, resource, mode, True, value)
        except BaseException as exc:  # noqa: BLE001 - per-call isolation
            results[idx] = ToolCallResult(persona_id, resource, mode, False,
                                          error=f"{type(exc).__name__}: {exc}")

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(calls) or 1))) as pool:
        futures = [pool.submit(run_one, i, call) for i, call in enumerate(calls)]
        for fut in futures:
            fut.result()
    return [r for r in results if r is not None]


__all__ = [
    "ToolLockError", "LockTimeoutError", "DeadlockError", "ToolLockManager",
    "ToolCallResult", "run_parallel_tools", "TOKEN",
]
