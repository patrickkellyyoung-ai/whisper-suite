"""APEX-100 acceptance: recovery controls over lifecycle + task queue."""
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import AgentState  # noqa: E402
from apex.planning.comm_history import CommunicationJournal  # noqa: E402
from apex.planning.task_queue import PersistentTaskQueue  # noqa: E402
from apex.runtime.lifecycle import AgentLifecycleStore  # noqa: E402
from apex.runtime.recovery_api import RecoveryAPI  # noqa: E402


@pytest.fixture()
def env(tmp_path):
    lifecycle = AgentLifecycleStore(tmp_path / "life.db")
    queue = PersistentTaskQueue(tmp_path / "queue.db")
    journal = CommunicationJournal(tmp_path / "comm.db")
    api = RecoveryAPI(lifecycle, queue, journal=journal, stale_after_seconds=2.0)
    yield lifecycle, queue, journal, api
    lifecycle.close(); queue.close(); journal.close()


def _agent_at(lifecycle, name, target):
    rec = lifecycle.create_agent(name)
    routes = {
        AgentState.READY: [AgentState.READY],
        AgentState.PLANNING: [AgentState.READY, AgentState.PLANNING],
        AgentState.EXECUTING: [AgentState.READY, AgentState.PLANNING, AgentState.EXECUTING],
        AgentState.FAILED: [AgentState.READY, AgentState.PLANNING, AgentState.FAILED],
        AgentState.COMPLETED: [AgentState.READY, AgentState.PLANNING,
                               AgentState.EXECUTING, AgentState.COMPLETED],
    }
    for step in routes.get(target, []):
        lifecycle.transition(rec.agent_id, step)
    return rec


def test_health_snapshot_counts(env):
    lifecycle, queue, journal, api = env
    _agent_at(lifecycle, "run1", AgentState.EXECUTING)
    _agent_at(lifecycle, "bad1", AgentState.FAILED)
    _agent_at(lifecycle, "done1", AgentState.COMPLETED)
    t = queue.enqueue("job")
    queue.claim_next("dead-worker")
    snap = api.snapshot()
    assert snap["agents_by_state"] == {"EXECUTING": 1, "FAILED": 1, "COMPLETED": 1}
    assert snap["tasks_by_status"] == {"running": 1}
    health = api.health_report()
    assert health.failed_agents and len(health.failed_agents) == 1
    assert t.task_id not in health.stuck_running  # just started: not stale yet


def test_pause_and_resume_all(env):
    lifecycle, queue, journal, api = env
    a = _agent_at(lifecycle, "a", AgentState.EXECUTING)
    b = _agent_at(lifecycle, "b", AgentState.PLANNING)
    c = _agent_at(lifecycle, "c", AgentState.COMPLETED)
    paused = api.pause_all()
    assert set(paused.affected) == {a.agent_id, b.agent_id}
    assert lifecycle.get_agent(c.agent_id).state is AgentState.COMPLETED  # terminal untouched
    resumed = api.resume_all()
    assert set(resumed.affected) == {a.agent_id, b.agent_id}
    assert lifecycle.get_agent(a.agent_id).state is AgentState.READY


def test_restart_failed_and_cancel(env):
    lifecycle, queue, journal, api = env
    bad = _agent_at(lifecycle, "bad", AgentState.FAILED)
    done = _agent_at(lifecycle, "done", AgentState.COMPLETED)
    rep = api.restart_failed()
    assert rep.affected == [bad.agent_id]
    assert lifecycle.get_agent(bad.agent_id).state is AgentState.READY
    assert lifecycle.get_agent(done.agent_id).state is AgentState.COMPLETED
    cancel = api.cancel_agent(bad.agent_id)
    assert cancel.affected == [bad.agent_id]
    assert lifecycle.get_agent(bad.agent_id).state is AgentState.CANCELLED
    assert api.cancel_agent(done.agent_id).skipped == [done.agent_id]  # terminal skipped, no error


def test_recover_stuck_releases_dead_worker_tasks(env):
    lifecycle, queue, journal, api = env
    t = queue.enqueue("stuck-job")
    queue.claim_next("dead-worker")
    time.sleep(2.2)  # past stale_after_seconds=2.0 (timestamps are second-resolution)
    health = api.health_report()
    assert health.stuck_running == [t.task_id]
    rep = api.recover_stuck()
    assert rep.affected == [t.task_id]
    task = queue.get_task(t.task_id)
    assert task.status == "pending" and task.owner is None and task.attempts == 1
    # Another worker can claim it now.
    claimed = queue.claim_next("rescuer")
    assert claimed.task_id == t.task_id and claimed.owner == "rescuer"


def test_recover_all_and_journal_decisions(env):
    lifecycle, queue, journal, api = env
    bad = _agent_at(lifecycle, "bad", AgentState.FAILED)
    t = queue.enqueue("stuck")
    queue.claim_next("dead")
    time.sleep(2.2)
    result = api.recover_all()
    assert result["released_stuck"] == [t.task_id]
    assert result["restarted_failed"] == [bad.agent_id]
    assert result["after"]["stuck_running"] == []
    decisions = journal.replay("recovery").decisions
    actions = {d.payload["decision"] for d in decisions}
    assert {"recover_stuck", "restart_failed"} <= actions


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: recovery controls (pause/resume/restart/stuck-release) verified end-to-end")
        print("APEX-100 PASS: task recovery control interface")
    raise SystemExit(rc)
