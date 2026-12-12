"""APEX-090 acceptance: reconstructs full timeline of a multi-agent task."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ChatMessage  # noqa: E402
from apex.planning.comm_history import CommunicationJournal  # noqa: E402


@pytest.fixture()
def journal(tmp_path):
    with CommunicationJournal(tmp_path / "comm.db") as j:
        yield j


def _scenario(j):
    t = "task-42"
    e1 = j.record_decision(t, "planner", "use planner->coder->reviewer pipeline",
                           "dag depth 3")
    e2 = j.record_handoff(t, "planner", "coder", {"assignment": "implement parser"},
                          causation_id=e1.seq)
    e3 = j.record_message(t, "coder", ChatMessage("user", "parser done, 42 tests pass"),
                          recipient="reviewer", causation_id=e2.seq)
    e4 = j.record(t, "coder", "tool_call", payload={"tool": "pytest", "ok": True},
                  causation_id=e3.seq)
    e5 = j.record_handoff(t, "coder", "reviewer", {"artifact": "parser.py"},
                          causation_id=e4.seq)
    e6 = j.record_decision(t, "reviewer", "approve parser", "all green",
                           causation_id=e5.seq)
    e7 = j.record_handoff(t, "reviewer", "planner", {"verdict": "approved"},
                          causation_id=e6.seq)
    return [e1, e2, e3, e4, e5, e6, e7]


def test_full_timeline_reconstruction(journal):
    events = _scenario(journal)
  # insertion order preserved exactly
    timeline = journal.timeline("task-42")
    assert [e.seq for e in timeline] == [e.seq for e in events]
    assert [e.kind for e in timeline] == [
        "decision", "handoff", "message", "tool_call", "handoff", "decision", "handoff"]


def test_replay_summary_participants_and_edges(journal):
    _scenario(journal)
    replay = journal.replay("task-42")
    assert replay.participants == ["coder", "planner", "reviewer"]
    assert [(h.agent_id, h.recipient) for h in replay.handoffs] == [
        ("planner", "coder"), ("coder", "reviewer"), ("reviewer", "planner")]
    assert [d.payload["decision"] for d in replay.decisions] == [
        "use planner->coder->reviewer pipeline", "approve parser"]
    summary = replay.summary()
    assert summary["events"] == 7
    assert summary["kind_counts"] == {"decision": 2, "handoff": 3, "message": 1, "tool_call": 1}
    assert summary["first_at"] and summary["last_at"]


def test_causation_ancestry_chain(journal):
    events = _scenario(journal)
    chain = journal.ancestry(events[-1].seq)
    assert [e.seq for e in chain] == [e.seq for e in events]  # full chain back to root


def test_message_content_and_search(journal):
    _scenario(journal)
    hits = journal.search("task-42", "parser done")
    assert len(hits) == 1 and hits[0].payload["content"] == "parser done, 42 tests pass"
    assert journal.search("task-42", "no-such-text") == []
    coder_events = journal.events_by_agent("task-42", "coder")
    assert [e.kind for e in coder_events] == ["message", "tool_call", "handoff"]


def test_persistence_across_reopen(tmp_path):
    db = tmp_path / "comm.db"
    with CommunicationJournal(db) as j:
        _scenario(j)
    with CommunicationJournal(db) as j2:
        timeline = j2.timeline("task-42")
        assert len(timeline) == 7
        exported = json.loads(j2.export_json("task-42"))
        assert exported[0]["payload"]["decision"].startswith("use planner")
        assert j2.replay("task-42").summary()["events"] == 7


def test_validation_and_empty_task(journal):
    assert journal.timeline("nope") == []
    assert journal.replay("nope").events == []
    with pytest.raises(ValueError):
        journal.record("t", "a", "bogus-kind")
    with pytest.raises(TypeError):
        journal.record("t", "a", "note", payload={"x": object()})


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: full multi-agent timeline reconstructed from persistent journal")
        print("APEX-090 PASS: persistent agent communication journal")
    raise SystemExit(rc)
