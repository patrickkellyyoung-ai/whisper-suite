"""Tests for APEX-047 (apex/tools/mcp_exec.py)."""

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from apex.tools.mcp_exec import execute_mcp_tool


def _real_echo_tool(name: str, args: dict) -> dict:
    return {"tool": name, "echoed": args["message"].upper(), "count": args.get("count", 1)}


def test_mcp_exec_valid_and_invalid_schemas() -> None:
    schema = {
        "type": "object",
        "required": ["message"],
        "additionalProperties": False,
        "properties": {
            "message": {"type": "string"},
            "count": {"type": "integer"},
        },
    }

    ok_res = execute_mcp_tool("echo_upper", {"message": "hello", "count": 2}, schema, _real_echo_tool)
    assert ok_res.ok is True
    assert ok_res.output == {"tool": "echo_upper", "echoed": "HELLO", "count": 2}

    bad_missing = execute_mcp_tool("echo_upper", {"count": 2}, schema, _real_echo_tool)
    assert bad_missing.ok is False
    assert "Missing required argument" in (bad_missing.error or "")

    bad_type = execute_mcp_tool("echo_upper", {"message": "hi", "count": True}, schema, _real_echo_tool)
    assert bad_type.ok is False
    assert "must be integer" in (bad_type.error or "")

    bad_extra = execute_mcp_tool("echo_upper", {"message": "hi", "extra": 1}, schema, _real_echo_tool)
    assert bad_extra.ok is False
    assert "Unexpected arguments" in (bad_extra.error or "")


if __name__ == "__main__":
    test_mcp_exec_valid_and_invalid_schemas()
    print("APEX-047 PASS: mcp_exec.py invoked tool and rejected invalid schemas")