"""WHISP-224: Structured `async` / `await` task groups & cancellation."""
from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable, Coroutine, TypeVar

T = TypeVar("T")


class TaskGroup:
    """Structured concurrency task group that cancels all children on exit/error."""

    def __init__(self) -> None:
        self._tasks: list[asyncio.Task[Any]] = []

    def spawn(self, coro: Coroutine[Any, Any, T]) -> asyncio.Task[T]:
        task = asyncio.create_task(coro)
        self._tasks.append(task)
        return task

    async def __aenter__(self) -> "TaskGroup":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            for t in self._tasks:
                if not t.done():
                    t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=exc_type is not None)


async def gather(*aws: Awaitable[Any]) -> list[Any]:
    return list(await asyncio.gather(*aws))


async def with_timeout(coro: Awaitable[T], timeout_s: float) -> T:
    return await asyncio.wait_for(coro, timeout=timeout_s)


def run_async(fn: Callable[..., Coroutine[Any, Any, T]], *args: Any, **kwargs: Any) -> T:
    return asyncio.run(fn(*args, **kwargs))
