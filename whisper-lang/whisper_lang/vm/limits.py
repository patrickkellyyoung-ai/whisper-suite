"""Per-execution call/dispatch guardrails for the Whisper interpreter and VM."""
from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

T = TypeVar("T")


def _positive(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class ExecutionLimits:
    max_steps: int = 100_000
    max_depth: int = 64

    def __post_init__(self) -> None:
        _positive("max_steps", self.max_steps)
        _positive("max_depth", self.max_depth)


class LimitExceeded(Exception):
    """Typed runtime failure carrying the limit and an immutable guest call trace."""

    def __init__(self, code: str, limit: int, observed: int, frames: tuple[str, ...]):
        self.code = code
        self.limit = limit
        self.observed = observed
        self.frames = frames
        self.message = f"{code}: limit {limit}, attempted {observed}"
        super().__init__(self.message)


class ExecutionGuard:
    """One guard per execution; a tripped budget stays failed until execution ends.

    Call frame() at each guest function entry and step() at every instruction
    dispatch or loop iteration. call() wraps real recursive host implementations.
    The guard is execution-local, not a shared cross-thread scheduler.
    """

    def __init__(self, limits: ExecutionLimits | None = None):
        self.limits = ExecutionLimits() if limits is None else limits
        if not isinstance(self.limits, ExecutionLimits):
            raise TypeError("limits must be ExecutionLimits")
        self.steps = 0
        self._frames: list[str] = []
        self._failure: tuple[str, int, int, tuple[str, ...]] | None = None

    @property
    def frames(self) -> tuple[str, ...]:
        return tuple(self._frames)

    def _ensure_running(self) -> None:
        if self._failure is not None:
            raise LimitExceeded(*self._failure)

    def _trip(self, code: str, limit: int, observed: int, frames: tuple[str, ...]) -> None:
        self._failure = (code, limit, observed, frames)
        raise LimitExceeded(*self._failure)

    def step(self, count: int = 1) -> None:
        _positive("step count", count)
        self._ensure_running()
        self.steps += count
        if self.steps > self.limits.max_steps:
            self._trip("STEP_LIMIT", self.limits.max_steps, self.steps, self.frames)

    @contextmanager
    def frame(self, name: str) -> Iterator[None]:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("frame name must be a nonempty string")
        self._ensure_running()
        trace = (*self._frames, name)
        if len(trace) > self.limits.max_depth:
            self._trip("STACK_DEPTH_LIMIT", self.limits.max_depth, len(trace), trace)
        # A deliberately large guest limit must not bypass the host's own stack.
        host_limit = max(1, sys.getrecursionlimit() - 64)
        host_depth = 0
        current = sys._getframe()
        try:
            while current is not None:
                host_depth += 1
                current = current.f_back
        finally:
            del current
        if host_depth >= host_limit:
            self._trip("HOST_STACK_LIMIT", host_limit, host_depth, trace)
        self.step()
        self._frames.append(name)
        try:
            yield
        finally:
            self._frames.pop()

    def call(self, function: Callable[..., T], *args, **kwargs) -> T:
        with self.frame(getattr(function, "__name__", type(function).__name__)):
            return function(*args, **kwargs)


def main() -> int:
    import pytest

    result = pytest.main([str(ROOT / "tests" / "test_whisp_075_limits.py"), "-q"])
    if result == 0:
        print("WHISP_075_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
