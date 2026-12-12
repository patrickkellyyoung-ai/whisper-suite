"""APEX-097 acceptance: resume skips completed steps; corruption detected and walked back."""
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.runtime.resume import (  # noqa: E402
    CheckpointError,
    CheckpointResumeEngine,
    CheckpointStore,
)


def _steps(counter, fail_at=None):
    def make(i):
        def step(state):
            counter.append(i)
            if fail_at is not None and i == fail_at and counter.count(i) == 1:
                raise RuntimeError(f"crash at step {i}")
            state = dict(state)
            state[f"step{i}"] = i * 10
            state["total"] = state.get("total", 0) + i
            return state
        return step
    return [make(i) for i in range(4)]


def test_crash_and_resume_skips_completed_steps(tmp_path):
    db = tmp_path / "ckpt.db"
    counter: list[int] = []
    store = CheckpointStore(db)
    engine = CheckpointResumeEngine(store)
    with pytest.raises(RuntimeError, match="crash at step 2"):
        engine.run("task-1", _steps(counter, fail_at=2))
    assert counter == [0, 1, 2]  # step 2 attempted and crashed
    store.close()

    # "Process restart": fresh store+engine on the same file.
    store2 = CheckpointStore(db)
    counter.clear()
    report = CheckpointResumeEngine(store2).run("task-1", _steps(counter))
    assert counter == [2, 3]  # steps 0,1 NOT re-executed
    assert report.resumed_from_step == 1
    assert report.executed_steps == [2, 3]
    assert report.final_state == {"step0": 0, "step1": 10, "step2": 20, "step3": 30, "total": 6}
    store2.close()


def test_full_run_checkpoints_every_step(tmp_path):
    store = CheckpointStore(tmp_path / "c.db")
    report = CheckpointResumeEngine(store).run("t", _steps([]))
    assert report.executed_steps == [0, 1, 2, 3]
    assert store.steps("t") == [0, 1, 2, 3]
    latest = store.load("t")
    assert latest.step == 3 and latest.state["total"] == 6
    store.close()


def test_tampered_checkpoint_detected_and_walked_back(tmp_path):
    db = tmp_path / "c.db"
    store = CheckpointStore(db)
    CheckpointResumeEngine(store).run("t", _steps([]))
    # Tamper step 3's payload directly in SQLite.
    con = sqlite3.connect(str(db))
    con.execute("UPDATE checkpoints SET state_json = ? WHERE task_id='t' AND step=3",
                ('{"total": 999}',))
    con.commit(); con.close()
    with pytest.raises(CheckpointError):
        store.load("t", 3)
    valid = store.latest_valid("t")
    assert valid is not None and valid.step == 2
    store.close()


def test_prune_keeps_latest(tmp_path):
    store = CheckpointStore(tmp_path / "c.db")
    CheckpointResumeEngine(store).run("t", _steps([]))
    assert store.prune("t", keep_last=2) == 2
    assert store.steps("t") == [2, 3]
    assert store.prune("t", keep_last=2) == 0
    store.close()


def test_rerun_completed_task_executes_nothing(tmp_path):
    store = CheckpointStore(tmp_path / "c.db")
    engine = CheckpointResumeEngine(store)
    engine.run("t", _steps([]))
    counter: list[int] = []
    report = engine.run("t", _steps(counter))
    assert counter == [] and report.executed_steps == []
    assert report.final_state["total"] == 6
    store.close()


def test_non_dict_step_result_rejected(tmp_path):
    store = CheckpointStore(tmp_path / "c.db")
    with pytest.raises(CheckpointError):
        CheckpointResumeEngine(store).run("t", [lambda s: [1, 2, 3]])
    store.close()


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: crash-resume skips completed steps; corruption detected and walked back")
        print("APEX-097 PASS: checkpoint resume engine")
    raise SystemExit(rc)
