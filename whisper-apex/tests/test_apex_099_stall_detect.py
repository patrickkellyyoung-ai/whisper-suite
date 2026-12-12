"""APEX-099 acceptance: stalled tasks/agents and event loops detected accurately."""
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import AgentState  # noqa: E402
from apex.planning.comm_history import CommunicationJournal  # noqa: E402
from apex.planning.task_queue import PersistentTaskQueue  # noqa: E402
from apex.runtime.lifecycle import AgentLifecycleStore  # noqa: E402
from apex.runtime.stall_detect import (  # noqa: E402
    StallDetector,
    detect_loops,
    detect_stalled_agents,
    detect_stalled_tasks,
)

NOW = datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc)


def _iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def test_stalled_tasks_threshold_boundary():
    queue_tasks = []
    from apex.planning.task_queue import Task
    def mk(tid, status, started):
        return Task(task_id=tid, title=tid, status=status, started_at=started,
                    created_at=_iso(NOW), updated_at=_iso(NOW))
    queue_tasks = [
        mk("old", "running", _iso(NOW - timedelta(seconds=1000))),
        mk("fresh", "running", _iso(NOW - timedelta(seconds=10))),
        mk("edge", "running", _iso(NOW - timedelta(seconds=300))),   # exactly at threshold: not > 
        mk("done", "completed", _iso(NOW - timedelta(seconds=9999))),
        mk("pend", "pending", _iso(NOW - timedelta(seconds=9999))),
    ]
    stalled = detect_stalled_tasks(queue_tasks, now=NOW, threshold_seconds=300)
    assert [s.task_id for s in stalled] == ["old"]
    assert stalled[0].idle_seconds == 1000.0


def test_stalled_agents_only_executing_planning():
    from apex.runtime.lifecycle import AgentRecord
    def mk(aid, state, updated):
        return AgentRecord(aid, aid, state, {}, "", updated)
    agents = [
        mk("exec-old", AgentState.EXECUTING, _iso(NOW - timedelta(seconds=900))),
        mk("plan-old", AgentState.PLANNING, _iso(NOW - timedelta(seconds=900))),
        mk("ready-old", AgentState.READY, _iso(NOW - timedelta(seconds=9000))),  # not active work
        mk("exec-fresh", AgentState.EXECUTING, _iso(NOW - timedelta(seconds=5))),
    ]
    stalled = detect_stalled_agents(agents, now=NOW, threshold_seconds=300)
    assert {s.agent_id for s in stalled} == {"exec-old", "plan-old"}


def test_loop_detection_counts_and_window():
    class Ev:
        def __init__(self, agent, kind, payload, at):
            self.agent_id, self.kind, self.payload, self.at = agent, kind, payload, at
    events = []
    base = NOW
    for i in range(6):  # identical tool_call payload x6 within window
        events.append(Ev("bot", "tool_call", {"tool": "search", "q": "x"},
                         _iso(base + timedelta(seconds=i * 10))))
    for i in range(4):  # varied payloads: no loop
        events.append(Ev("bot", "message", {"content": f"unique {i}"},
                         _iso(base + timedelta(seconds=i))))
    loops = detect_loops(events, threshold_count=5, window_seconds=600)
    assert len(loops) == 1
    assert loops[0].agent_id == "bot" and loops[0].kind == "tool_call" and loops[0].count == 6
    # Outside the window the same repetition is not flagged.
    spaced = [Ev("bot", "tool_call", {"tool": "search", "q": "x"},
                 _iso(base + timedelta(seconds=i * 3600))) for i in range(6)]
    assert detect_loops(spaced, threshold_count=5, window_seconds=600) == []


def test_sweep_integrates_stores_and_journal(tmp_path):
    lifecycle = AgentLifecycleStore(tmp_path / "life.db")
    rec = lifecycle.create_agent("stuck-agent")
    lifecycle.mark_ready(rec.agent_id)
    lifecycle.start_planning(rec.agent_id)
    lifecycle.start_execution(rec.agent_id)
    # Backdate the agent's updated_at by 1h (simulating a dead worker).
    con = sqlite3.connect(str(tmp_path / "life.db"))
    old = _iso(datetime.now(timezone.utc) - timedelta(hours=1))
    con.execute("UPDATE agents SET updated_at = ? WHERE agent_id = ?", (old, rec.agent_id))
    con.commit(); con.close()

    queue = PersistentTaskQueue(tmp_path / "q.db")
    t = queue.enqueue("stuck-job")
    queue.claim_next("ghost-worker")
    con = sqlite3.connect(str(tmp_path / "q.db"))
    con.execute("UPDATE tasks SET started_at = ? WHERE task_id = ?",
                (old, t.task_id))
    con.commit(); con.close()

    journal = CommunicationJournal(tmp_path / "comm.db")
    for _ in range(5):
        journal.record("task-x", "stuck-agent", "tool_call",
                       payload={"tool": "search", "q": "loop"})

    detector = StallDetector(lifecycle, queue, journal=journal,
                             threshold_seconds=300, loop_threshold=5,
                             loop_window_seconds=3600)
    report = detector.sweep(task_id="task-x")
    assert not report.healthy
    assert [s.task_id for s in report.stalled_tasks] == [t.task_id]
    assert [a.agent_id for a in report.stalled_agents] == [rec.agent_id]
    assert len(report.loops) == 1 and report.loops[0].count == 5
    payload = report.to_dict()
    assert payload["stalled_tasks"][0]["owner"] == "ghost-worker"
    lifecycle.close(); queue.close(); journal.close()


def test_healthy_system_reports_clean(tmp_path):
    lifecycle = AgentLifecycleStore(tmp_path / "life.db")
    queue = PersistentTaskQueue(tmp_path / "q.db")
    rec = lifecycle.create_agent("fresh")
    lifecycle.mark_ready(rec.agent_id)
    queue.enqueue("fresh-job")
    detector = StallDetector(lifecycle, queue, threshold_seconds=300)
    report = detector.sweep()
    assert report.healthy is True
    assert report.to_dict()["stalled_tasks"] == []
    lifecycle.close(); queue.close()


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: stalled tasks/agents and repeated-event loops detected at exact thresholds")
        print("APEX-099 PASS: stalled-task & loop detector")
    raise SystemExit(rc)
