"""APEX-099: stalled-task & loop detector.

Detects two failure shapes in a running swarm:

* **Stalls** — queue tasks stuck in ``running`` past a staleness
  threshold (dead worker), and lifecycle agents stuck in
  EXECUTING/PLANNING with no state change past the same threshold.
* **Loops** — one agent repeating the identical journal event
  (kind + canonical payload) at least ``loop_threshold`` times inside a
  trailing window: the signature of a retry/tool loop going nowhere.

Detection is pure over snapshots (tasks/agents/events in, report out) so
it is testable without sleeps at second resolution; ``now`` is injectable
and timestamps parse ISO-8601 with or without tzinfo (naive treated UTC).
``sweep()`` wires the live lifecycle store, task queue, and optional
communication journal together.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable

from apex.contracts import AgentState, utc_now
from apex.planning.task_queue import PersistentTaskQueue, Task
from apex.runtime.lifecycle import AgentLifecycleStore, AgentRecord


def _parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


@dataclass
class StalledTask:
    task_id: str
    owner: str | None
    idle_seconds: float
    started_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__}


@dataclass
class StalledAgent:
    agent_id: str
    state: str
    idle_seconds: float
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__}


@dataclass
class LoopDetection:
    agent_id: str
    kind: str
    payload_sha256: str
    count: int
    first_at: str = ""
    last_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__}


@dataclass
class StallReport:
    stalled_tasks: list[StalledTask] = field(default_factory=list)
    stalled_agents: list[StalledAgent] = field(default_factory=list)
    loops: list[LoopDetection] = field(default_factory=list)
    generated_at: str = ""

    @property
    def healthy(self) -> bool:
        return not (self.stalled_tasks or self.stalled_agents or self.loops)

    def to_dict(self) -> dict[str, Any]:
        return {"healthy": self.healthy, "generated_at": self.generated_at,
                "stalled_tasks": [t.to_dict() for t in self.stalled_tasks],
                "stalled_agents": [a.to_dict() for a in self.stalled_agents],
                "loops": [l.to_dict() for l in self.loops]}


def detect_stalled_tasks(tasks: Iterable[Task], *, now: datetime,
                         threshold_seconds: float) -> list[StalledTask]:
    out = []
    for t in tasks:
        if t.status != "running":
            continue
        started = _parse_ts(t.started_at)
        if started is None:
            continue
        idle = (now - started).total_seconds()
        if idle > threshold_seconds:
            out.append(StalledTask(t.task_id, t.owner, idle, t.started_at or ""))
    return sorted(out, key=lambda s: -s.idle_seconds)


def detect_stalled_agents(agents: Iterable[AgentRecord], *, now: datetime,
                          threshold_seconds: float) -> list[StalledAgent]:
    out = []
    for a in agents:
        if a.state not in (AgentState.EXECUTING, AgentState.PLANNING):
            continue
        updated = _parse_ts(a.updated_at)
        if updated is None:
            continue
        idle = (now - updated).total_seconds()
        if idle > threshold_seconds:
            out.append(StalledAgent(a.agent_id, a.state.value, idle, a.updated_at))
    return sorted(out, key=lambda s: -s.idle_seconds)


def event_signature(event) -> tuple[str, str, str]:
    canonical = json.dumps(getattr(event, "payload", {}), sort_keys=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return (event.agent_id, event.kind, digest)


def detect_loops(events: Iterable[Any], *, threshold_count: int = 5,
                 window_seconds: float | None = None) -> list[LoopDetection]:
    """Repeated identical (agent, kind, payload) events within the window."""
    if threshold_count < 2:
        raise ValueError("threshold_count must be >= 2")
    grouped: dict[tuple[str, str, str], deque] = {}
    found: dict[tuple[str, str, str], LoopDetection] = {}
    for e in events:
        sig = event_signature(e)
        at = _parse_ts(getattr(e, "at", None))
        dq = grouped.setdefault(sig, deque())
        dq.append(e)
        if window_seconds is not None and at is not None:
            while dq and _parse_ts(getattr(dq[0], "at", None)) is not None and \
                    (at - _parse_ts(dq[0].at)).total_seconds() > window_seconds:
                dq.popleft()
        if len(dq) >= threshold_count and sig not in found:
            found[sig] = LoopDetection(
                agent_id=sig[0], kind=sig[1], payload_sha256=sig[2],
                count=len(dq),
                first_at=getattr(dq[0], "at", "") or "",
                last_at=getattr(e, "at", "") or "")
        elif sig in found:
            found[sig].count = len(dq)
            found[sig].last_at = getattr(e, "at", "") or found[sig].last_at
    return sorted(found.values(), key=lambda d: (-d.count, d.agent_id, d.kind))


class StallDetector:
    def __init__(self, lifecycle: AgentLifecycleStore, queue: PersistentTaskQueue,
                 journal: Any | None = None, *, threshold_seconds: float = 300.0,
                 loop_threshold: int = 5, loop_window_seconds: float | None = 600.0):
        self.lifecycle = lifecycle
        self.queue = queue
        self.journal = journal
        self.threshold_seconds = float(threshold_seconds)
        self.loop_threshold = int(loop_threshold)
        self.loop_window_seconds = loop_window_seconds

    def sweep(self, task_id: str | None = None, *, now: datetime | None = None) -> StallReport:
        moment = now or datetime.now(timezone.utc)
        report = StallReport(generated_at=utc_now())
        report.stalled_tasks = detect_stalled_tasks(
            self.queue.list_tasks(), now=moment, threshold_seconds=self.threshold_seconds)
        report.stalled_agents = detect_stalled_agents(
            self.lifecycle.list_agents(), now=moment, threshold_seconds=self.threshold_seconds)
        if self.journal is not None:
            events: list[Any] = []
            if task_id is not None:
                events = self.journal.timeline(task_id)
            else:
                # No task filter available on the journal: caller passes task_id
                # for scoped loop detection; unscoped sweeps skip loop detection.
                events = []
            report.loops = detect_loops(events, threshold_count=self.loop_threshold,
                                        window_seconds=self.loop_window_seconds)
        return report
