"""Parallel worker execution engine (APEX-083).

Runs the tasks of a ``TaskDag`` concurrently, each in its own isolated worker
context, starting a task the moment *its own* prerequisites have finished (no
layer barrier: a slow task in one branch never holds up an unrelated branch).

Isolation: what a task gets, and what cannot leak
    * a **dedicated thread per task** running in a **fresh, empty
      ``contextvars.Context``** - a ``ContextVar`` or ``threading.local`` value
      set by one task is invisible to every other task, including a later task
      that would have reused a pooled thread;
    * its own **state dict** (``ctx.state``) and **scratch directory**
      (``ctx.workdir``), unique per task and removed afterwards;
    * its dependencies' results as **deep copies** (``ctx.inputs``): a task that
      mutates an input cannot affect siblings, downstream tasks or the report.

Not isolated, said plainly: tasks share one process, so ``os.environ``, the
working directory and module-level globals are common to all of them. Tasks
that need that level of separation belong in subprocesses.

Scheduling and failure
    Independent ready tasks start in sorted id order, at most ``max_workers``
    at a time. A task that raises is ``failed``; everything downstream of it is
    ``skipped`` (never started) while unrelated branches carry on. With
    ``fail_fast=True`` the first failure also cancels every task that has not
    started yet. ``cancel()`` does the same on demand and sets ``ctx.cancelled``
    so running tasks can stop cooperatively (threads cannot be killed).

The report records, per task, its status, result or error, worker id, thread
id and monotonic start/finish times, plus the measured peak concurrency.
"""

from __future__ import annotations

import contextvars
import copy
import queue
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Union

try:
    import apex  # noqa: F401
except ImportError:  # run as a script: python apex/planning/parallel_exec.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from apex.contracts import ApexError  # noqa: E402
from apex.planning.dag import TaskDag  # noqa: E402

COMPLETED, FAILED, SKIPPED, CANCELLED = "completed", "failed", "skipped", "cancelled"
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


class ParallelExecError(ApexError):
    def __init__(self, code: str, message: str, *, cause: Optional[str] = None) -> None:
        super().__init__(code, message, recoverable=False, cause=cause)


@dataclass
class WorkerContext:
    """Everything one task may touch. Created fresh per task; never shared."""

    task_id: str
    worker_id: str
    workdir: Path
    state: Dict[str, Any]
    inputs: Dict[str, Any]
    cancelled: threading.Event
    logs: List[str] = field(default_factory=list)

    def log(self, message: str) -> None:
        self.logs.append(str(message))


@dataclass
class TaskOutcome:
    task_id: str
    status: str
    result: Any = None
    error: Optional[str] = None
    error_type: Optional[str] = None
    traceback: Optional[str] = None
    reason: Optional[str] = None            # why a task was skipped / cancelled
    worker_id: Optional[str] = None
    thread_id: Optional[int] = None
    started: Optional[float] = None         # time.perf_counter() at start / finish (monotonic, sub-microsecond)
    finished: Optional[float] = None
    logs: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == COMPLETED

    @property
    def duration(self) -> Optional[float]:
        return None if self.started is None or self.finished is None else self.finished - self.started


@dataclass
class ExecutionReport:
    outcomes: Dict[str, TaskOutcome]
    peak_concurrency: int
    wall_seconds: float

    @property
    def ok(self) -> bool:
        return all(o.ok for o in self.outcomes.values())

    def by_status(self, status: str) -> List[str]:
        return sorted(t for t, o in self.outcomes.items() if o.status == status)

    def results(self) -> Dict[str, Any]:
        return {t: o.result for t, o in self.outcomes.items() if o.ok}


Runner = Callable[[WorkerContext], Any]


def _predecessors(dag: TaskDag) -> Dict[str, set]:
    """Prerequisites of every task (read from the DAG's own bookkeeping)."""
    nodes = getattr(dag, "_nodes", None)
    preds = getattr(dag, "_preds", None)
    if nodes is None or preds is None:
        raise ParallelExecError("DAG_UNSUPPORTED", "dag must be an apex.planning.dag.TaskDag")
    return {n: set(preds.get(n, ())) for n in nodes}


class ParallelExecutor:
    """Execute a ``TaskDag`` with one runner per task (or one runner for all)."""

    def __init__(self, dag: TaskDag, runners: Union[Runner, Mapping[str, Runner]], *, max_workers: int = 4,
                 workdir_root: Optional[Union[str, Path]] = None, cleanup_workdirs: bool = True,
                 fail_fast: bool = False) -> None:
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise ParallelExecError("CONFIG_INVALID", f"max_workers must be a positive integer, got {max_workers!r}")
        self._preds = _predecessors(dag)
        if callable(runners):
            self._runners = {t: runners for t in self._preds}
        else:
            if not isinstance(runners, Mapping):
                raise ParallelExecError("CONFIG_INVALID", "runners must be a callable or a mapping task_id -> callable")
            missing = sorted(set(self._preds) - set(runners))
            extra = sorted(set(runners) - set(self._preds))
            if missing or extra:
                raise ParallelExecError("RUNNERS_MISMATCH", "runners do not match the DAG's tasks",
                                        cause=f"missing: {missing}; unknown: {extra}")
            bad = sorted(t for t, fn in runners.items() if not callable(fn))
            if bad:
                raise ParallelExecError("CONFIG_INVALID", f"runners must be callable: {bad}")
            self._runners = dict(runners)
        self.max_workers = max_workers
        self._root_given = workdir_root is not None
        self._root = Path(workdir_root) if workdir_root is not None else None
        self.cleanup_workdirs = bool(cleanup_workdirs)
        self.fail_fast = bool(fail_fast)
        self._cancelled = threading.Event()
        self._reason_cancel = "cancelled by caller"

    def cancel(self, reason: str = "cancelled by caller") -> None:
        """Stop starting tasks and tell running ones (``ctx.cancelled``) to wind down."""
        self._reason_cancel = reason
        self._cancelled.set()

    # -- execution ---------------------------------------------------------------------------
    def run(self) -> ExecutionReport:
        began = time.perf_counter()
        self._cancelled.clear()
        root = self._root if self._root_given else Path(tempfile.mkdtemp(prefix="apex_parallel_"))
        root.mkdir(parents=True, exist_ok=True)
        outcomes: Dict[str, TaskOutcome] = {}
        results: Dict[str, Any] = {}
        # task -> unfinished prerequisites, shrinking as they complete. Each set is copied: self._preds must stay
        # intact, both so ctx.inputs can still name a task's dependencies and so the executor can run again.
        pending = {t: set(p) for t, p in self._preds.items()}
        done_q: "queue.Queue[TaskOutcome]" = queue.Queue()
        running: Dict[str, threading.Thread] = {}
        made_dirs: List[Path] = []
        peak = 0
        counter = 0
        try:
            while pending or running:
                ready = sorted(t for t, p in pending.items() if not p)
                while ready and len(running) < self.max_workers and not self._cancelled.is_set():
                    task_id = ready.pop(0)
                    del pending[task_id]
                    counter += 1
                    ctx = self._make_context(task_id, counter, root, outcomes, results, made_dirs)
                    if isinstance(ctx, TaskOutcome):  # a dependency result could not be isolated
                        outcomes[task_id] = ctx
                        self._propagate(pending, outcomes, task_id, ctx)
                        continue
                    thread = threading.Thread(target=self._worker, args=(ctx, done_q), daemon=True,
                                              name=f"apex-worker-{counter}")
                    running[task_id] = thread
                    peak = max(peak, len(running))
                    thread.start()
                if self._cancelled.is_set():
                    for task_id in sorted(pending):
                        outcomes[task_id] = TaskOutcome(task_id, CANCELLED, reason=self._reason_cancel)
                    pending.clear()
                if not running:
                    continue
                outcome = done_q.get()
                running.pop(outcome.task_id).join()
                outcomes[outcome.task_id] = outcome
                self._propagate(pending, outcomes, outcome.task_id, outcome)
                if outcome.ok:
                    results[outcome.task_id] = outcome.result
                elif self.fail_fast and not self._cancelled.is_set():
                    self.cancel(f"fail_fast after {outcome.task_id!r} failed")
        finally:
            if self.cleanup_workdirs:
                for d in made_dirs:
                    shutil.rmtree(d, ignore_errors=True)
                if not self._root_given:
                    shutil.rmtree(root, ignore_errors=True)
        return ExecutionReport(outcomes=dict(sorted(outcomes.items())), peak_concurrency=peak,
                               wall_seconds=time.perf_counter() - began)

    @staticmethod
    def _propagate(pending: Dict[str, set], outcomes: Dict[str, TaskOutcome], finished: str,
                   outcome: TaskOutcome) -> None:
        """A task finished: release its dependents on success; on failure skip its whole downstream."""
        if outcome.ok:
            for prereqs in pending.values():
                prereqs.discard(finished)
            return
        stack = [t for t, p in pending.items() if finished in p]
        doomed: List[str] = []
        while stack:
            t = stack.pop()
            if t in doomed or t not in pending:
                continue
            doomed.append(t)
            stack.extend(d for d, p in pending.items() if t in p)
        for t in sorted(doomed):
            del pending[t]
            outcomes[t] = TaskOutcome(t, SKIPPED, reason=f"prerequisite {finished!r} {outcome.status}")

    def _make_context(self, task_id: str, n: int, root: Path, outcomes: Dict[str, TaskOutcome],
                      results: Dict[str, Any], made_dirs: List[Path]) -> Union[WorkerContext, TaskOutcome]:
        inputs: Dict[str, Any] = {}
        for dep in sorted(self._preds[task_id]):
            try:
                inputs[dep] = copy.deepcopy(results[dep])
            except Exception as exc:
                return TaskOutcome(task_id, FAILED, error=f"cannot isolate the result of {dep!r}: {exc}",
                                   error_type="IsolationError", reason=f"result of {dep!r} is not copyable")
        workdir = root / f"{n:04d}-{_UNSAFE.sub('_', task_id).strip('._-') or 'task'}"
        workdir.mkdir(parents=True, exist_ok=False)
        made_dirs.append(workdir)
        return WorkerContext(task_id=task_id, worker_id=f"worker-{n}", workdir=workdir, state={}, inputs=inputs,
                             cancelled=self._cancelled)

    def _worker(self, ctx: WorkerContext, done_q: "queue.Queue[TaskOutcome]") -> None:
        outcome = TaskOutcome(ctx.task_id, COMPLETED, worker_id=ctx.worker_id, thread_id=threading.get_ident())
        outcome.started = time.perf_counter()
        try:
            # a brand-new empty Context: no ContextVar value from any other task (or from the caller) can be seen
            outcome.result = contextvars.Context().run(self._runners[ctx.task_id], ctx)
        except BaseException as exc:  # a task must never be able to hang the scheduler
            outcome.status = FAILED
            outcome.error = f"{type(exc).__name__}: {exc}"
            outcome.error_type = type(exc).__name__
            outcome.traceback = traceback.format_exc()
        outcome.finished = time.perf_counter()
        outcome.logs = list(ctx.logs)
        done_q.put(outcome)


def main() -> int:
    """Self-check: three independent tasks must be in flight at the same moment."""
    dag = TaskDag()
    for t in ("a", "b", "c"):
        dag.add_task(t)
    gate = threading.Barrier(3)

    def runner(ctx: WorkerContext) -> str:
        gate.wait(timeout=5)  # only returns if all three tasks are running at once
        ctx.state["me"] = ctx.task_id
        return ctx.state["me"]

    report = ParallelExecutor(dag, runner, max_workers=3).run()
    ok = report.ok and report.peak_concurrency == 3 and report.results() == {"a": "a", "b": "b", "c": "c"}
    print("APEX083_PARALLEL_OK" if ok else "APEX083_PARALLEL_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
