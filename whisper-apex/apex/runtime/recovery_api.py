"""APEX-100: task recovery control interface.

``RecoveryAPI`` sits over the agent lifecycle store (APEX-001) and the
persistent task queue (APEX-081) and exposes the operator controls needed
after crashes and failures:

* ``health_report`` / ``snapshot`` — live counts of agents by state and
  tasks by status, plus failed agents and stale running tasks.
* ``pause_all`` / ``resume_all`` — EXECUTING/PLANNING/WAITING agents to
  PAUSED, then PAUSED back to READY (only legal machine paths).
* ``restart_failed`` — FAILED agents back to READY (the machine's only
  retry exit); terminal agents (COMPLETED/CANCELLED) are never touched.
* ``recover_stuck`` — running queue tasks idle past a threshold (dead
  workers) are released back to pending for claiming, attempts preserved.
* ``cancel_agent`` — any non-terminal agent to CANCELLED.

Every recovery action is optionally journaled as a decision into the
communication journal (APEX-090) when one is supplied.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from apex.contracts import AgentState, utc_now
from apex.planning.task_queue import PersistentTaskQueue
from apex.runtime.lifecycle import AgentLifecycleStore


@dataclass
class RecoveryHealth:
    agents_by_state: dict[str, int]
    tasks_by_status: dict[str, int]
    failed_agents: list[str]
    stuck_running: list[str]
    generated_at: str = ""

    @property
    def ok(self) -> bool:
        return not self.stuck_running

    def to_dict(self) -> dict[str, Any]:
        return {"agents_by_state": self.agents_by_state,
                "tasks_by_status": self.tasks_by_status,
                "failed_agents": self.failed_agents,
                "stuck_running": self.stuck_running,
                "generated_at": self.generated_at or utc_now()}


@dataclass
class ActionReport:
    action: str
    affected: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "affected": self.affected, "skipped": self.skipped}


class RecoveryAPI:
    def __init__(self, lifecycle: AgentLifecycleStore, queue: PersistentTaskQueue,
                 journal: Any | None = None, *, stale_after_seconds: float = 300.0):
        self.lifecycle = lifecycle
        self.queue = queue
        self.journal = journal
        self.stale_after_seconds = float(stale_after_seconds)

    # -- introspection ------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        agents = self.lifecycle.list_agents()
        tasks = self.queue.list_tasks()
        return {
            "generated_at": utc_now(),
            "agents_by_state": dict(Counter(a.state.value for a in agents)),
            "tasks_by_status": dict(Counter(t.status for t in tasks)),
            "agents": [{"agent_id": a.agent_id, "name": a.name, "state": a.state.value,
                        "version": a.version} for a in agents],
            "tasks": [{"task_id": t.task_id, "title": t.title, "status": t.status,
                       "owner": t.owner, "priority": t.priority,
                       "attempts": t.attempts} for t in tasks],
        }

    def health_report(self) -> RecoveryHealth:
        agents = self.lifecycle.list_agents()
        tasks = self.queue.list_tasks()
        return RecoveryHealth(
            agents_by_state=dict(Counter(a.state.value for a in agents)),
            tasks_by_status=dict(Counter(t.status for t in tasks)),
            failed_agents=[a.agent_id for a in agents if a.state is AgentState.FAILED],
            stuck_running=self._stuck_task_ids(),
            generated_at=utc_now())

    def _stuck_task_ids(self) -> list[str]:
        # Peek-only version of release_stale: same staleness rule, no mutation.
        from datetime import datetime, timezone
        now_dt = datetime.now(timezone.utc)
        stuck = []
        for t in self.queue.list_tasks():
            if t.status != "running" or not t.started_at:
                continue
            try:
                started = datetime.fromisoformat(t.started_at.replace("Z", "+00:00"))
            except ValueError:
                continue
            if started.tzinfo is None:
                started = started.replace(tzinfo=timezone.utc)
            if (now_dt - started).total_seconds() > self.stale_after_seconds:
                stuck.append(t.task_id)
        return stuck

    # -- journaling -------------------------------------------------------------------
    def _journal(self, report: ActionReport) -> ActionReport:
        if self.journal is not None and report.affected:
            self.journal.record_decision(
                "recovery", "recovery-api", report.action,
                rationale=f"affected={report.affected} skipped={report.skipped}")
        return report

    # -- controls -----------------------------------------------------------------------
    def pause_all(self) -> ActionReport:
        report = ActionReport("pause_all")
        for agent in self.lifecycle.list_agents():
            if agent.state in (AgentState.EXECUTING, AgentState.PLANNING, AgentState.WAITING):
                self.lifecycle.pause(agent.agent_id, "recovery: pause_all")
                report.affected.append(agent.agent_id)
            else:
                report.skipped.append(agent.agent_id)
        return self._journal(report)

    def resume_all(self) -> ActionReport:
        report = ActionReport("resume_all")
        for agent in self.lifecycle.list_agents():
            if agent.state is AgentState.PAUSED:
                self.lifecycle.mark_ready(agent.agent_id, "recovery: resume_all")
                report.affected.append(agent.agent_id)
            else:
                report.skipped.append(agent.agent_id)
        return self._journal(report)

    def restart_failed(self) -> ActionReport:
        report = ActionReport("restart_failed")
        for agent in self.lifecycle.list_agents():
            if agent.state is AgentState.FAILED:
                self.lifecycle.retry(agent.agent_id, "recovery: restart_failed")
                report.affected.append(agent.agent_id)
            else:
                report.skipped.append(agent.agent_id)
        return self._journal(report)

    def cancel_agent(self, agent_id: str, reason: str = "recovery: cancel") -> ActionReport:
        report = ActionReport("cancel_agent")
        agent = self.lifecycle.get_agent(agent_id)
        if agent.state in (AgentState.COMPLETED, AgentState.CANCELLED):
            report.skipped.append(agent_id)
        else:
            self.lifecycle.cancel(agent_id, reason)
            report.affected.append(agent_id)
        return self._journal(report)

    def recover_stuck(self) -> ActionReport:
        released = self.queue.release_stale(self.stale_after_seconds)
        report = ActionReport("recover_stuck", affected=list(released))
        return self._journal(report)

    def recover_all(self) -> dict[str, Any]:
        """Full recovery sweep: release stuck tasks, restart failed agents."""
        health_before = self.health_report().to_dict()
        stuck = self.recover_stuck()
        restarted = self.restart_failed()
        return {"before": health_before,
                "released_stuck": stuck.affected,
                "restarted_failed": restarted.affected,
                "after": self.health_report().to_dict()}
