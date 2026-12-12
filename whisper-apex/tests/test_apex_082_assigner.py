"""APEX-082 acceptance: unsupported worker assignments are rejected."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.planning.assigner import (  # noqa: E402
    AssignmentRejected,
    CapabilityAssigner,
    Worker,
    rejection_reasons,
    task_requirements,
)
from apex.planning.task_queue import PersistentTaskQueue  # noqa: E402


def _task(title="job", **payload):
    return title, payload


def test_tool_and_model_matching(tmp_path):
    with PersistentTaskQueue(tmp_path / "q.db") as q:
        t = q.enqueue("needs search+gpu", payload={
            "required_tools": ["search", "read_file"], "required_model": "llama-gpu"})
        a = CapabilityAssigner()
        a.register_worker(Worker("w1", tools=frozenset({"read_file"}), models=frozenset({"llama-gpu"})))
        with pytest.raises(AssignmentRejected) as ei:
            a.assign("w1", t)
        assert any("search" in r for r in ei.value.reasons)  # missing tool named
        a.register_worker(Worker("w2", tools=frozenset({"search", "read_file"}),
                                 models=frozenset({"other"})))
        with pytest.raises(AssignmentRejected) as ei2:
            a.assign("w2", t)
        assert any("llama-gpu" in r for r in ei2.value.reasons)  # model mismatch named
        a.register_worker(Worker("w3", tools=frozenset({"search", "read_file"}),
                                 models=frozenset({"llama-gpu"})))
        made = a.assign("w3", t)
        assert made.worker_id == "w3" and a.get_worker("w3").inflight == 1


def test_capacity_offline_and_wildcard_model(tmp_path):
    with PersistentTaskQueue(tmp_path / "q.db") as q:
        t = q.enqueue("job", payload={"required_model": "anything"})
        a = CapabilityAssigner()
        a.register_worker(Worker("busy", models=frozenset({"*"}), max_concurrent=1))
        a.register_worker(Worker("off", models=frozenset({"*"}), online=False))
        a.assign("busy", t)
        with pytest.raises(AssignmentRejected) as ei:
            a.assign("busy", t)
        assert any("capacity" in r for r in ei.value.reasons)
        with pytest.raises(AssignmentRejected) as ei2:
            a.assign("off", t)
        assert any("offline" in r for r in ei2.value.reasons)
        # Wildcard model worker still subject to capacity: second distinct task rejected.
        t2 = q.enqueue("job2")
        with pytest.raises(AssignmentRejected):
            a.assign("busy", t2)


def test_assign_all_greedy_skips_unservable(tmp_path):
    with PersistentTaskQueue(tmp_path / "q.db") as q:
        t1 = q.enqueue("needs gpu", payload={"required_model": "gpu-x", "required_tools": ["search"]})
        t2 = q.enqueue("plain")
        t3 = q.enqueue("needs unavailable tool", payload={"required_tools": ["teleport"]})
        a = CapabilityAssigner()
        a.register_worker(Worker("gpu", tools=frozenset({"search"}), models=frozenset({"gpu-x"})))
        a.register_worker(Worker("cpu", tools=frozenset(), models=frozenset({"cpu-y"}), max_concurrent=4))
        made, skipped = a.assign_all([t1, t2, t3])
        assert [(m.task_id, m.worker_id) for m in made] == [(t1.task_id, "gpu"), (t2.task_id, "cpu")]
        assert skipped == [t3]


def test_queue_integration_respects_prereqs_and_capabilities(tmp_path):
    with PersistentTaskQueue(tmp_path / "q.db") as q:
        a_task = q.enqueue("first", payload={"required_tools": ["search"]})
        b_task = q.enqueue("second-blocked", prerequisites=[a_task.task_id])
        assigner = CapabilityAssigner()
        assigner.register_worker(Worker("w-capable", tools=frozenset({"search"})))
        assigner.register_worker(Worker("w-plain", tools=frozenset()))
        made = assigner.assign_from_queue(q)
        # Only the ready, servable task is claimed; blocked task stays pending.
        assert [m.task_id for m in made] == [a_task.task_id]
        assert made[0].worker_id == "w-capable"
        assert q.get_task(a_task.task_id).status == "running"
        assert q.get_task(b_task.task_id).status == "pending"
        # After completing the first, the blocked task becomes assignable.
        q.complete(a_task.task_id)
        assigner.release(made[0])
        made2 = assigner.assign_from_queue(q)
        assert [m.task_id for m in made2] == [b_task.task_id]


def test_requirements_extraction_and_unknown_worker(tmp_path):
    with PersistentTaskQueue(tmp_path / "q.db") as q:
        t = q.enqueue("x", payload={"required_tools": ["grep"], "required_model": "m1"})
        tools, model = task_requirements(t)
        assert tools == frozenset({"grep"}) and model == "m1"
        a = CapabilityAssigner()
        with pytest.raises(AssignmentRejected):
            a.assign("ghost", t)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: only capable available workers receive ready tasks; mismatches rejected with reasons")
        print("APEX-082 PASS: capability-matched agent assignment")
    raise SystemExit(rc)
