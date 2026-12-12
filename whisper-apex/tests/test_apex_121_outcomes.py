"""APEX-121: acceptance test for Task outcome recorder."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.eval.outcomes import OutcomeRecorder, OutcomeError  # noqa: E402


@pytest.fixture()
def recorder(tmp_path):
    with OutcomeRecorder(tmp_path / "outcomes.db") as r:
        yield r


def test_record_success(recorder):
    out = recorder.record(
        "task-1",
        "success",
        duration_ms=1200,
        metrics={"tokens": 42, "score": 0.9},
        artifacts=["report.pdf"],
        prompt_version="v3",
        policy_version="p1",
    )
    assert out.task_id == "task-1"
    assert out.status == "success"
    assert out.duration_ms == 1200
    assert out.metrics["tokens"] == 42
    assert out.artifacts == ["report.pdf"]
    assert out.prompt_version == "v3"
    assert out.policy_version == "p1"
    assert out.error is None


def test_record_failure(recorder):
    out = recorder.record("task-2", "failure", error="timeout after 30s")
    assert out.status == "failure"
    assert out.error == "timeout after 30s"


def test_invalid_status_rejected(recorder):
    with pytest.raises(OutcomeError) as ei:
        recorder.record("task-3", "unknown")
    assert ei.value.code == "INVALID_STATUS"


def test_empty_task_id_rejected(recorder):
    with pytest.raises(OutcomeError):
        recorder.record("   ", "success")


def test_get_roundtrip(recorder):
    created = recorder.record("task-4", "success", duration_ms=500)
    fetched = recorder.get(created.outcome_id)
    assert fetched.outcome_id == created.outcome_id
    assert fetched.task_id == "task-4"


def test_list_for_task(recorder):
    recorder.record("task-5", "success")
    recorder.record("task-5", "failure", error="boom")
    recorder.record("task-6", "success")
    outcomes = recorder.list_for_task("task-5")
    assert len(outcomes) == 2
    assert outcomes[0].status == "success"
    assert outcomes[1].status == "failure"


def test_list_recent_and_filter(recorder):
    recorder.record("a", "success")
    recorder.record("b", "failure", error="x")
    recorder.record("c", "success")
    recent = recorder.list_recent(limit=10)
    assert len(recent) == 3
    failures = recorder.list_recent(status="failure")
    assert len(failures) == 1
    assert failures[0].task_id == "b"


def test_stats(recorder):
    recorder.record("s1", "success", duration_ms=1000)
    recorder.record("s2", "success", duration_ms=2000)
    recorder.record("s3", "failure", error="e")
    stats = recorder.stats()
    assert stats["total"] == 3
    assert stats["by_status"]["success"] == 2
    assert stats["by_status"]["failure"] == 1
    assert stats["avg_success_duration_ms"] == 1500


def test_unknown_outcome_raises(recorder):
    with pytest.raises(OutcomeError) as ei:
        recorder.get("nope")
    assert ei.value.code == "OUTCOME_NOT_FOUND"


def test_persistence_across_reopen(tmp_path):
    db = tmp_path / "persist.db"
    with OutcomeRecorder(db) as r:
        r.record("persist-task", "success", duration_ms=777)
    with OutcomeRecorder(db) as r2:
        outcomes = r2.list_for_task("persist-task")
        assert len(outcomes) == 1
        assert outcomes[0].duration_ms == 777


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
