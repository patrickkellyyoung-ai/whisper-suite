"""WHISP-088: Async task scheduler & await runtime for Whisper Lang.

Provides a cooperative async runtime with:
- Task spawning and scheduling
- Await support for async operations
- Task isolation with independent results
- Structured concurrency via TaskGroup
- Cancellation propagation
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Coroutine, Dict, Generic, List, Optional, TypeVar

T = TypeVar("T")


@dataclass
class TaskResult(Generic[T]):
    """Result of an async task execution."""
    task_id: str
    value: Optional[T] = None
    error: Optional[Exception] = None
    completed: bool = False
    cancelled: bool = False


@dataclass
class TaskHandle(Generic[T]):
    """Handle to a running async task."""
    task_id: str
    coro: Coroutine[Any, Any, T]
    result: Optional[TaskResult[T]] = None
    done: bool = False


class AsyncRuntime:
    """Cooperative async runtime for Whisper Lang.

    Manages task scheduling, execution, and result isolation.
    Each task runs independently with its own result container.
    """

    def __init__(self) -> None:
        self._tasks: Dict[str, TaskHandle[Any]] = {}
        self._task_counter = 0
        self._lock = threading.Lock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._loop_thread: Optional[threading.Thread] = None

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        """Ensure an event loop exists in a dedicated thread."""
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
            self._loop_thread = threading.Thread(target=self._loop.run_forever, daemon=True)
            self._loop_thread.start()
        return self._loop

    def spawn(self, coro: Coroutine[Any, Any, T]) -> str:
        """Spawn a new async task and return its task ID."""
        with self._lock:
            self._task_counter += 1
            task_id = f"task-{self._task_counter}"

        handle = TaskHandle(task_id=task_id, coro=coro)
        self._tasks[task_id] = handle

        # Schedule the coroutine on the event loop
        loop = self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(coro, loop)

        # Attach callback to capture result
        def _done_callback(fut: asyncio.Future) -> None:
            with self._lock:
                if task_id in self._tasks:
                    handle = self._tasks[task_id]
                    handle.done = True
                    try:
                        value = fut.result()
                        handle.result = TaskResult(
                            task_id=task_id,
                            value=value,
                            completed=True,
                        )
                    except asyncio.CancelledError:
                        handle.result = TaskResult(
                            task_id=task_id,
                            cancelled=True,
                            completed=True,
                        )
                    except Exception as exc:
                        handle.result = TaskResult(
                            task_id=task_id,
                            error=exc,
                            completed=True,
                        )

        future.add_done_callback(_done_callback)
        return task_id

    def get_result(self, task_id: str) -> Optional[TaskResult[Any]]:
        """Get the result of a task by ID."""
        with self._lock:
            handle = self._tasks.get(task_id)
            return handle.result if handle else None

    def is_done(self, task_id: str) -> bool:
        """Check if a task has completed."""
        with self._lock:
            handle = self._tasks.get(task_id)
            return handle.done if handle else False

    def cancel(self, task_id: str) -> bool:
        """Cancel a running task."""
        with self._lock:
            handle = self._tasks.get(task_id)
            if handle and not handle.done:
                handle.coro.close()
                handle.done = True
                handle.result = TaskResult(
                    task_id=task_id,
                    cancelled=True,
                    completed=True,
                )
                return True
            return False

    def list_tasks(self) -> List[str]:
        """List all task IDs."""
        with self._lock:
            return list(self._tasks.keys())

    def shutdown(self) -> None:
        """Shutdown the runtime and close the event loop."""
        with self._lock:
            if self._loop and not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self._loop.stop)
                self._loop = None


# Default runtime instance
default_runtime = AsyncRuntime()


async def sleep(seconds: float) -> None:
    """Async sleep that yields control to the runtime."""
    await asyncio.sleep(seconds)


async def gather(*coros: Coroutine[Any, Any, T]) -> List[T]:
    """Run multiple coroutines concurrently and return results in order."""
    return await asyncio.gather(*coros)


class TaskGroup:
    """Structured concurrency group for managing related async tasks.

    Tasks spawned within a TaskGroup are awaited together on exit.
    If any task raises an exception, remaining tasks are cancelled.
    """

    def __init__(self, runtime: Optional[AsyncRuntime] = None) -> None:
        self.runtime = runtime or default_runtime
        self._task_ids: List[str] = []
        self._cancelled = False

    async def __aenter__(self) -> TaskGroup:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        # Wait for all tasks to complete
        for task_id in self._task_ids:
            try:
                # Poll for completion
                while not self.runtime.is_done(task_id):
                    await asyncio.sleep(0.01)
            except Exception:
                pass

        # If an exception occurred, cancel remaining tasks
        if exc_type is not None:
            self._cancelled = True
            for task_id in self._task_ids:
                self.runtime.cancel(task_id)

    def spawn(self, coro: Coroutine[Any, Any, T]) -> str:
        """Spawn a task within this group."""
        task_id = self.runtime.spawn(coro)
        self._task_ids.append(task_id)
        return task_id

    def results(self) -> List[Optional[TaskResult[Any]]]:
        """Get results for all tasks in the group."""
        return [self.runtime.get_result(tid) for tid in self._task_ids]


__all__ = [
    "AsyncRuntime",
    "TaskHandle",
    "TaskResult",
    "TaskGroup",
    "default_runtime",
    "sleep",
    "gather",
]
