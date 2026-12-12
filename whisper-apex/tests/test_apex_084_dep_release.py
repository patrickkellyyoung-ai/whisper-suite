"""Dependency release backed by actual independent executable checks."""
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apex.planning.dep_release import DependencyError, DependencyReleaseEngine
from apex.planning.task_queue import TaskQueueError


def prepare(engine, tid):
    engine.queue.enqueue(tid, task_id=tid)
    engine.queue.claim_task(tid, "builder")
    engine.queue.complete(tid, result=f"artifact {tid}")


def verify_file(engine, tid, expected="correct"):
    command = [sys.executable, "-c",
               f"from pathlib import Path; assert Path({tid!r}).read_text()=={expected!r}; print('CHECK_OK')"]
    return engine.verify(tid, verifier="reviewer", command=command, token="CHECK_OK")


def test_all_prerequisites_need_independent_passes(tmp_path):
    with DependencyReleaseEngine(tmp_path / "tasks.db", tmp_path) as engine:
        for tid in ("a", "b"):
            prepare(engine, tid)
            (tmp_path / tid).write_text("correct")
        engine.queue.enqueue("dependent", task_id="c", prerequisites=["a", "b"])
        assert engine.queue.ready_tasks() == []
        assert engine.queue.claim_next("worker") is None
        with pytest.raises(TaskQueueError) as error:
            engine.queue.claim_task("c", "worker")
        assert error.value.code == "PREREQUISITES_UNMET"
        assert verify_file(engine, "a").passed
        assert engine.queue.ready_tasks() == []
        assert verify_file(engine, "b").passed
        assert [task.task_id for task in engine.queue.ready_tasks()] == ["c"]
        assert engine.queue.claim_next("worker").task_id == "c"
        assert engine.queue.claim_next("another") is None


def test_real_failure_and_reverification_keep_dependents_locked(tmp_path):
    with DependencyReleaseEngine(tmp_path / "tasks.db", tmp_path) as engine:
        prepare(engine, "a")
        engine.queue.enqueue("dependent", task_id="b", prerequisites=["a"])
        (tmp_path / "a").write_text("broken")
        failed = verify_file(engine, "a")
        assert not failed.passed and failed.returncode != 0
        assert "AssertionError" in failed.output
        assert engine.queue.claim_next("worker") is None
        (tmp_path / "a").write_text("correct")
        assert verify_file(engine, "a").passed
        assert [task.task_id for task in engine.queue.ready_tasks()] == ["b"]
        (tmp_path / "a").write_text("broken")
        assert not verify_file(engine, "a").passed
        assert engine.queue.claim_next("worker") is None


def test_independence_status_and_token_required(tmp_path):
    with DependencyReleaseEngine(tmp_path / "tasks.db", tmp_path) as engine:
        engine.queue.enqueue("pending", task_id="p")
        with pytest.raises(DependencyError) as error:
            engine.verify("p", verifier="reviewer", command=[sys.executable], token="OK")
        assert error.value.code == "NOT_COMPLETED"
        engine.queue.cancel("p")
        prepare(engine, "a")
        with pytest.raises(DependencyError) as error:
            engine.verify("a", verifier="builder", command=[sys.executable], token="OK")
        assert error.value.code == "NOT_INDEPENDENT"
        engine.queue.enqueue("child", task_id="b", prerequisites=["a"])
        (tmp_path / "a").write_text("correct")
        command = [sys.executable, "-c", "from pathlib import Path; assert Path('a').read_text()=='correct'"]
        verdict = engine.verify("a", verifier="reviewer", command=command, token="OK")
        assert verdict.returncode == 0 and not verdict.passed
        assert engine.queue.ready_tasks() == []


def test_persistence_and_stale_or_tampered_evidence(tmp_path):
    database = tmp_path / "tasks.db"
    with DependencyReleaseEngine(database, tmp_path) as engine:
        prepare(engine, "a")
        (tmp_path / "a").write_text("correct")
        engine.queue.enqueue("child", task_id="b", prerequisites=["a"])
        assert verify_file(engine, "a").passed
    with DependencyReleaseEngine(database, tmp_path) as engine:
        assert [task.task_id for task in engine.queue.ready_tasks()] == ["b"]
        with sqlite3.connect(database) as connection:
            connection.execute("UPDATE tasks SET result='changed' WHERE task_id='a'")
        assert engine.queue.ready_tasks() == []
        assert verify_file(engine, "a").passed
        with sqlite3.connect(database) as connection:
            connection.execute("UPDATE dependency_verifications SET output='CHECK_OK\\ntampered' WHERE task_id='a'")
        assert engine.queue.claim_next("worker") is None


def test_timeout_is_explicit_and_blocks_release(tmp_path):
    with DependencyReleaseEngine(tmp_path / "tasks.db", tmp_path) as engine:
        prepare(engine, "a")
        engine.queue.enqueue("child", task_id="b", prerequisites=["a"])
        command = [sys.executable, "-c", "import time; time.sleep(2); print('OK')"]
        result = engine.verify("a", verifier="reviewer", command=command, token="OK", timeout=0.1)
        assert not result.passed and result.returncode is None
        assert result.reason == "verification timed out"
        assert engine.queue.claim_next("worker") is None


def main():
    rc = pytest.main([__file__, "-q"])
    if rc == 0:
        print("APEX084_DEP_RELEASE_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
