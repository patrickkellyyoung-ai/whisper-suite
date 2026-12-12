"""APEX-081 acceptance: WAL SQLite queue survives restart with intact state."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.planning.task_queue import PersistentTaskQueue, TaskQueueError  # noqa: E402


@pytest.fixture()
def db(tmp_path):
    return tmp_path / "queue.db"


def test_wal_mode_and_enqueue_claim_complete(db):
    with PersistentTaskQueue(db) as q:
        assert q.journal_mode.lower() == "wal"
        t = q.enqueue("first", payload={"x": 1}, priority=1)
        assert t.status == "pending" and t.payload == {"x": 1}
        claimed = q.claim_next("worker-1")
        assert claimed.task_id == t.task_id and claimed.owner == "worker-1"
        assert claimed.status == "running" and claimed.attempts == 1 and claimed.started_at
        done = q.complete(t.task_id, result="ok")
        assert done.status == "completed" and done.result == "ok" and done.finished_at
        assert q.claim_next("worker-1") is None


def test_priority_and_fifo_ordering(db):
    with PersistentTaskQueue(db) as q:
        low = q.enqueue("low", priority=1)
        high = q.enqueue("high", priority=10)
        mid = q.enqueue("mid", priority=5)
        order = []
        while (t := q.claim_next("w")) is not None:
            order.append(t.task_id)
            q.complete(t.task_id)
        assert order == [high.task_id, mid.task_id, low.task_id]


def test_prerequisites_gate_claiming(db):
    with PersistentTaskQueue(db) as q:
        a = q.enqueue("a")
        b = q.enqueue("b", prerequisites=[a.task_id])
        first = q.claim_next("w")
        assert first.task_id == a.task_id  # b blocked until a completes
        q.complete(a.task_id)
        second = q.claim_next("w")
        assert second.task_id == b.task_id


def test_unknown_prereq_and_cycle_rejected(db):
    with PersistentTaskQueue(db) as q:
        with pytest.raises(TaskQueueError):
            q.enqueue("x", prerequisites=["ghost"])
        a = q.enqueue("a")
        with pytest.raises(TaskQueueError):
            q.enqueue("self-cycle", task_id=a.task_id, prerequisites=[a.task_id])


def test_fail_retries_then_parks_failed(db):
    with PersistentTaskQueue(db) as q:
        t = q.enqueue("flaky", max_attempts=2)
        c1 = q.claim_next("w")
        assert q.fail(t.task_id, "boom").status == "pending"   # attempt 1 of 2
        c2 = q.claim_next("w2")
        assert c2.task_id == t.task_id and c2.attempts == 2
        final = q.fail(t.task_id, "boom again")
        assert final.status == "failed" and final.error == "boom again" and final.finished_at
        assert q.claim_next("w") is None


def test_double_claim_prevented_across_instances(db):
    with PersistentTaskQueue(db) as q1, PersistentTaskQueue(db) as q2:
        t = q1.enqueue("only-one")
        c1 = q1.claim_next("w1")
        c2 = q2.claim_next("w2")  # same DB file, second connection
        assert c1.task_id == t.task_id and c2 is None


def test_restart_persistence_intact(db):
    with PersistentTaskQueue(db) as q:
        a = q.enqueue("alpha", payload={"n": 1}, priority=3)
        b = q.enqueue("beta", prerequisites=[a.task_id])
        q.claim_next("w")
        q.complete(a.task_id, result="done-a")
    with PersistentTaskQueue(db) as q2:  # simulated process restart
        assert q2.journal_mode.lower() == "wal"
        ta = q2.get_task(a.task_id)
        assert ta.status == "completed" and ta.result == "done-a" and ta.payload == {"n": 1}
        nxt = q2.claim_next("w2")
        assert nxt.task_id == b.task_id and nxt.owner == "w2"
        assert {t.task_id: t.status for t in q2.list_tasks()} == {
            a.task_id: "completed", b.task_id: "running"}


def test_cancel_and_invalid_states(db):
    with PersistentTaskQueue(db) as q:
        t = q.enqueue("cancel-me")
        assert q.cancel(t.task_id).status == "cancelled"
        with pytest.raises(TaskQueueError):
            q.cancel(t.task_id)
        with pytest.raises(TaskQueueError):
            q.complete(t.task_id)  # not running
        with pytest.raises(TaskQueueError):
            q.get_task("ghost")


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: WAL SQLite queue survives restart; claims atomic, prereqs gated, retries bounded")
        print("APEX-081 PASS: persistent SQLite task queue")
    raise SystemExit(rc)
