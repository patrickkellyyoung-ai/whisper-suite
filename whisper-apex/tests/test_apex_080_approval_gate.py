import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import AgentState
from apex.planning.approval_gate import ApprovalGate, ApprovalRequired


def test_execution_blocks_until_approval_is_recorded():
    gate = ApprovalGate()
    record = gate.submit("edit-9", "rewrite the parser")
    assert record["state"] == AgentState.WAITING
    try:
        gate.execute("edit-9")
        raise AssertionError("ran without approval")
    except ApprovalRequired as exc:
        assert exc.plan_id == "edit-9"
    approval = gate.approve("edit-9", "Kelly")
    assert approval["actor"] == "Kelly"
    assert approval["at"]
    assert gate.execute("edit-9") == "rewrite the parser"


def test_blank_actor_is_not_an_approval():
    gate = ApprovalGate()
    gate.submit("edit-2", "drop the cache")
    try:
        gate.approve("edit-2", "  ")
        raise AssertionError("blank actor accepted")
    except Exception as exc:
        assert getattr(exc, "code", "") == "malformed"
    try:
        gate.execute("edit-2")
        raise AssertionError("ran after a blank approval")
    except ApprovalRequired:
        pass
