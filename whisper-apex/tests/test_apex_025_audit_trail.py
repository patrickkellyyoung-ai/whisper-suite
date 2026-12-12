"""APEX-025: routing history survives after the task writer is closed."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.providers.audit_trail import AuditError, RoutingAudit


def test_history_reconstructs_after_task_completion(tmp_path: Path):
    db = tmp_path / "audit.db"
    writer = RoutingAudit(db)
    writer.record(
        "task-42",
        provider="atlas",
        model="llama-local",
        reason="lowest latency local model",
        latency_ms=18.0,
        cost=0.0,
    )
    writer.record(
        "task-42",
        provider="openai",
        model="gpt-cloud",
        reason="local model timed out",
        fallback=True,
        latency_ms=220.0,
        cost=0.014,
    )
    writer.record(
        "task-7",
        provider="atlas",
        model="llama-local",
        reason="unrelated task",
        latency_ms=5.0,
        cost=0.0,
    )
    writer.close()

    reader = RoutingAudit(db)
    history = reader.history("task-42")
    reader.close()
    assert [row["provider"] for row in history] == ["atlas", "openai"]
    assert [row["model"] for row in history] == ["llama-local", "gpt-cloud"]
    assert history[0]["fallback"] is False
    assert history[1]["fallback"] is True
    assert history[1]["reason"] == "local model timed out"
    assert history[0]["latency_ms"] == 18.0
    assert abs(history[1]["cost"] - 0.014) < 1e-9
    assert all(row["created_at"].endswith("Z") for row in history)


def test_rejects_incomplete_decisions(tmp_path: Path):
    audit = RoutingAudit(tmp_path / "audit.db")
    try:
        audit.record("task", provider="", model="m", reason="because")
        raise AssertionError("blank provider must fail")
    except AuditError as exc:
        assert "provider" in str(exc)
    try:
        audit.record("task", provider="atlas", model="m", reason="because", latency_ms=-1)
        raise AssertionError("negative latency must fail")
    except AuditError as exc:
        assert "latency" in str(exc)
    assert audit.history("task") == []
    audit.close()
