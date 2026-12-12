"""APEX-082: capability-matched agent assignment.

Assigns ready tasks only to available workers whose tool/model
capabilities match the task's requirements. Matching rules:

* **Tools:** every required tool must be in the worker's toolset.
* **Model:** a required model must be in the worker's model set (workers
  advertising ``"*"`` accept any model).
* **Availability:** offline workers never take work; online workers are
  capped at ``max_concurrent`` in-flight assignments.
* **Readiness:** queue-backed assignment only ever claims tasks the
  persistent queue reports ready (prerequisites completed), via the
  atomic ``claim_task`` — assignment and claim cannot race.

Unsupported assignments raise ``AssignmentRejected`` carrying every
reason. ``assign_all`` greedily matches a ready-task list against the
worker pool in queue order (priority, then FIFO), skipping tasks no
available worker can serve rather than forcing a mismatch.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from apex.contracts import ApexError
from apex.planning.task_queue import PersistentTaskQueue, Task


class AssignmentRejected(ApexError):
    def __init__(self, task_id: str, worker_id: str, reasons: list[str]):
        super().__init__(code="ASSIGNMENT_REJECTED",
                         message=f"task {task_id!r} cannot go to worker {worker_id!r}: "
                                 + "; ".join(reasons))
        self.task_id, self.worker_id = task_id, worker_id
        self.reasons = list(reasons)


@dataclass
class Worker:
    worker_id: str
    tools: frozenset[str] = frozenset()
    models: frozenset[str] = frozenset()
    max_concurrent: int = 1
    online: bool = True
    inflight: int = 0

    def __post_init__(self):
        if self.max_concurrent < 1:
            raise ValueError("max_concurrent must be >= 1")


@dataclass
class Assignment:
    task_id: str
    worker_id: str
    task: Task


def task_requirements(task: Task) -> tuple[frozenset[str], str | None]:
    payload: dict[str, Any] = task.payload or {}
    tools = frozenset(str(t) for t in payload.get("required_tools", []))
    model = payload.get("required_model")
    return tools, (str(model) if model else None)


def rejection_reasons(worker: Worker, task: Task) -> list[str]:
    reasons: list[str] = []
    if not worker.online:
        reasons.append("worker is offline")
    if worker.inflight >= worker.max_concurrent:
        reasons.append(f"worker at capacity ({worker.inflight}/{worker.max_concurrent})")
    req_tools, req_model = task_requirements(task)
    missing_tools = sorted(req_tools - worker.tools)
    if missing_tools:
        reasons.append(f"missing tools: {', '.join(missing_tools)}")
    if req_model and "*" not in worker.models and req_model not in worker.models:
        reasons.append(f"model {req_model!r} not supported (has {sorted(worker.models)})")
    return reasons


class CapabilityAssigner:
    def __init__(self):
        self._workers: dict[str, Worker] = {}

    def register_worker(self, worker: Worker) -> Worker:
        self._workers[worker.worker_id] = worker
        return worker

    def get_worker(self, worker_id: str) -> Worker:
        try:
            return self._workers[worker_id]
        except KeyError:
            raise AssignmentRejected("", worker_id, [f"unknown worker {worker_id!r}"]) from None

    def workers(self) -> list[Worker]:
        return sorted(self._workers.values(), key=lambda w: w.worker_id)

    def assign(self, worker_id: str, task: Task) -> Assignment:
        """Assign one specific task to one worker, rejecting any mismatch."""
        worker = self.get_worker(worker_id)
        reasons = rejection_reasons(worker, task)
        if reasons:
            raise AssignmentRejected(task.task_id, worker_id, reasons)
        worker.inflight += 1
        return Assignment(task.task_id, worker_id, task)

    def release(self, assignment: Assignment) -> None:
        worker = self._workers.get(assignment.worker_id)
        if worker is not None and worker.inflight > 0:
            worker.inflight -= 1

    def assign_all(self, tasks: list[Task]) -> tuple[list[Assignment], list[Task]]:
        """Greedy match in given order; returns (assignments, unassigned tasks)."""
        made: list[Assignment] = []
        skipped: list[Task] = []
        for task in tasks:
            placed = False
            for worker in self.workers():
                if not rejection_reasons(worker, task):
                    made.append(self.assign(worker.worker_id, task))
                    placed = True
                    break
            if not placed:
                skipped.append(task)
        return made, skipped

    def assign_from_queue(self, queue: PersistentTaskQueue) -> list[Assignment]:
        """Claim ready queue tasks onto capable available workers (atomic per task)."""
        made: list[Assignment] = []
        for task in queue.ready_tasks():
            for worker in self.workers():
                if rejection_reasons(worker, task):
                    continue
                claimed = queue.claim_task(task.task_id, worker.worker_id)
                worker.inflight += 1
                made.append(Assignment(claimed.task_id, worker.worker_id, claimed))
                break
        return made
