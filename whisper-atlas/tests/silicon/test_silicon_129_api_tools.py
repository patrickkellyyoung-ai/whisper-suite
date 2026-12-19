"""OpenAI parallel tool dispatch tests for the Pure-Silicon engine."""
from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.api_tools import (
    ToolDispatchError, dispatch_messages, dispatch_tool_calls,
    validate_tool_declarations,
)

TOOLS = [
    {"type": "function", "function": {"name": "lookup", "parameters": {
        "type": "object", "properties": {"key": {"type": "string"}},
        "required": ["key"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "sum", "parameters": {
        "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"], "additionalProperties": False}}},
]


def test_multiple_calls_execute_concurrently_and_replies_keep_call_order() -> None:
    rendezvous = threading.Barrier(2)
    completed: list[str] = []

    def lookup(key: str) -> dict[str, str]:
        rendezvous.wait(timeout=2)
        completed.append("lookup")
        return {"found": key}

    def add(a: int, b: int) -> int:
        rendezvous.wait(timeout=2)
        completed.append("sum")
        return a + b

    raw = ('<tool_call>{"name":"lookup","arguments":{"key":"alpha"}}</tool_call>'
           '<tool_call>{"name":"sum","arguments":{"a":20,"b":22}}</tool_call>')
    results = dispatch_tool_calls(raw, tools=TOOLS, handlers={"lookup": lookup, "sum": add})
    assert completed == ["lookup", "sum"] or completed == ["sum", "lookup"]
    assert [r.name for r in results] == ["lookup", "sum"]
    assert json.loads(results[0].content) == {"found": "alpha"}
    assert json.loads(results[1].content) == 42
    messages = [result.as_message() for result in results]
    assert [message["tool_call_id"] for message in messages] == [result.call_id for result in results]
    assert all(message["role"] == "tool" for message in messages)


def test_openai_message_input_and_errors_are_explicit() -> None:
    raw = '<tool_call>{"name":"sum","arguments":{"a":2,"b":3}}</tool_call>'
    from atlas.api.tool_calls import parse_assistant_message
    message = parse_assistant_message(raw)
    result = dispatch_messages(message, tools=TOOLS, handlers={"sum": lambda a, b: a + b})
    assert len(result) == 1 and result[0]["content"] == "5"
    failed = dispatch_tool_calls(raw, tools=TOOLS,
                                handlers={"sum": lambda **_: (_ for _ in ()).throw(RuntimeError("offline"))})
    assert failed[0].error and json.loads(failed[0].content) == {"error": "offline"}
    with pytest.raises(RuntimeError, match="offline"):
        dispatch_tool_calls(raw, tools=TOOLS,
                            handlers={"sum": lambda **_: (_ for _ in ()).throw(RuntimeError("offline"))},
                            raise_handler_errors=True)


def test_calls_validate_fully_before_any_handler_runs() -> None:
    invoked: list[str] = []
    raw = ('<tool_call>{"name":"sum","arguments":{"a":1,"b":2}}</tool_call>'
           '<tool_call>{"name":"sum","arguments":{"a":"bad","b":2}}</tool_call>')
    with pytest.raises(ToolDispatchError, match="must be integer"):
        dispatch_tool_calls(raw, tools=TOOLS,
                            handlers={"sum": lambda **_: invoked.append("called")})
    assert invoked == []


def test_allow_list_duplicate_declarations_and_worker_limit() -> None:
    with pytest.raises(ToolDispatchError, match="duplicate tool declaration"):
        validate_tool_declarations([TOOLS[0], TOOLS[0]])
    raw = '<tool_call>{"name":"sum","arguments":{"a":1,"b":2}}</tool_call>'
    with pytest.raises(ValueError, match="max_workers"):
        dispatch_tool_calls(raw, tools=TOOLS, handlers={"sum": lambda a, b: a + b}, max_workers=0)
    with pytest.raises(ToolDispatchError, match="no approved handler"):
        dispatch_tool_calls(raw, tools=TOOLS, handlers={})


def main() -> int:
    result = pytest.main([__file__, "-q", "-s", "-p", "no:cacheprovider"])
    if result != pytest.ExitCode.OK:
        return int(result)
    print("SILICON-129 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
