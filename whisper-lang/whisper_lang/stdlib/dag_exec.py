"""Bounded threaded DAG execution with dependency validation and explicit failures."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import heapq
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from types import MappingProxyType

__all__ = ["Task", "DAG", "DagError", "TaskFailure", "run"]


class DagError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


class TaskFailure(DagError):
    def __init__(self, task: str):
        self.task = task
        super().__init__("TASK_FAILED", f"DAG task {task!r} failed; inspect the original exception cause")


def _name(name: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise DagError("INVALID_INPUT", "task names must be nonblank strings")


@dataclass(frozen=True)
class Task:
    function: Callable[[Mapping[str, object]], object]
    dependencies: Iterable[str] = ()

    def __post_init__(self):
        if not callable(self.function):
            raise DagError("INVALID_TASK", "task function must be callable")
        if isinstance(self.dependencies, (str, bytes)):
            raise DagError("INVALID_TASK", "dependencies must be an iterable of task names")
        dependencies = tuple(self.dependencies)
        for name in dependencies:
            _name(name)
        if len(set(dependencies)) != len(dependencies):
            raise DagError("INVALID_TASK", "duplicate dependencies are not allowed")
        object.__setattr__(self, "dependencies", dependencies)


class DAG:
    """Each function receives a read-only mapping of its direct dependency results.

    Values themselves remain user-owned objects, not deep copies. Graph errors
    are rejected before any function runs. At most workers tasks are submitted
    at once; ready tasks use lexical priority and results use topological order.
    On an observed failure, no new tasks start and unstarted futures cancel.
    Already running functions finish and are joined before the error returns.
    Threads overlap I/O; this is not a GIL-free CPU or hard-timeout executor.
    """

    def __init__(self, tasks: Mapping[str, Task], *, max_tasks: int = 10000):
        if type(max_tasks) is not int or max_tasks < 1:
            raise DagError("INVALID_INPUT", "max_tasks must be a positive integer")
        if not isinstance(tasks, Mapping) or not tasks:
            raise DagError("INVALID_GRAPH", "tasks must be a nonempty mapping")
        if len(tasks) > max_tasks:
            raise DagError("CAPACITY", "task graph exceeds max_tasks")
        owned = dict(tasks)
        for name, task in owned.items():
            _name(name)
            if not isinstance(task, Task):
                raise DagError("INVALID_TASK", "each graph value must be a Task")
            if any(dependency not in owned for dependency in task.dependencies):
                raise DagError("UNKNOWN_DEPENDENCY", f"task {name!r} refers to an unknown dependency")
        self._tasks = owned
        try:
            self._order = tuple(self._sorter().static_order())
        except CycleError as error:
            raise DagError("CYCLE", "dependency cycle: " + " -> ".join(error.args[1])) from error

    def _sorter(self) -> TopologicalSorter:
        return TopologicalSorter({name: self._tasks[name].dependencies for name in sorted(self._tasks)})

    def topological_order(self) -> list[str]:
        return list(self._order)

    def run(self, *, workers: int = 4) -> dict[str, object]:
        if type(workers) is not int or not 1 <= workers <= 64:
            raise DagError("INVALID_INPUT", "workers must be an integer from 1 to 64")
        sorter = self._sorter()
        sorter.prepare()
        ready = list(sorter.get_ready())
        heapq.heapify(ready)
        results: dict[str, object] = {}
        running: dict[Future[object], str] = {}
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="whisper-dag")
        try:
            while ready or running:
                while ready and len(running) < workers:
                    name = heapq.heappop(ready)
                    task = self._tasks[name]
                    inputs = MappingProxyType({dependency: results[dependency]
                                               for dependency in task.dependencies})
                    running[pool.submit(task.function, inputs)] = name
                completed, _ = wait(running, return_when=FIRST_COMPLETED)
                ordered = sorted(completed, key=lambda future: running[future])
                for future in ordered:
                    error = future.exception()
                    if error is not None:
                        if not isinstance(error, Exception):
                            raise error
                        raise TaskFailure(running[future]) from error
                for future in ordered:
                    name = running.pop(future)
                    results[name] = future.result()
                    sorter.done(name)
                for name in sorter.get_ready():
                    heapq.heappush(ready, name)
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
        return {name: results[name] for name in self._order}


def run(tasks: Mapping[str, Task], *, workers: int = 4,
        max_tasks: int = 10000) -> dict[str, object]:
    return DAG(tasks, max_tasks=max_tasks).run(workers=workers)


def main() -> int:
    import pytest

    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v03" / "test_whisp_462_dag.py"), "-q"])
    if result == 0:
        print("WHISP_462_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
