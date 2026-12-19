import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apex" / "mcp_client"))
from approval_gate import MCPApprovalGate


def main():
    gate = MCPApprovalGate(policy="auto_read_only")

    # 1. Read-only tool auto-approved
    d_read = gate.evaluate("list_files", {"path": "."}, {"readOnlyHint": True})
    assert d_read.approved is True
    assert d_read.requires_prompt is False
    assert d_read.risk_level == "low"

    # 2. Write tool requires prompt, can be remembered
    d_write = gate.evaluate("write_note", {"text": "hi"}, {"readOnlyHint": False})
    assert d_write.approved is False
    assert d_write.requires_prompt is True
    assert d_write.risk_level == "medium"
    req = gate.resolve(d_write.token, approve=True, remember=True)
    assert req.status == "approved"

    d_write2 = gate.evaluate("write_note", {"text": "hi2"}, {"readOnlyHint": False})
    assert d_write2.approved is True

    # 3. Destructive tool always requires prompt even if remembered
    d_del = gate.evaluate("drop_table", {"table": "users"}, {"destructiveHint": True})
    assert d_del.approved is False
    assert d_del.risk_level == "high"
    req_del = gate.resolve(d_del.token, approve=False, remember=True)
    assert req_del.status == "denied"
    assert "drop_table" not in gate.always_approved

    print("APEX2-041-R2_OK")


if __name__ == "__main__":
    main()
