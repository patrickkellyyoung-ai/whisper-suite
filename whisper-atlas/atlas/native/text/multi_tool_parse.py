"""Parallel multi-tool-call extractor & argument validator.

Pillar 3 of Whisper ATLAS v3.0 Zero-Wrapper: native tool calling, no llama.cpp.

The model emits zero or more tool calls in one response, each wrapped as

    <tool_call>{"name": "...", "arguments": {...}}</tool_call>

This module extracts every block in order, parses its JSON, checks the tool name
against the declared tool list, and validates the arguments against that tool's
JSON-schema subset (type, required, enum, properties, items). Calls are returned
in model order with OpenAI-style ids and JSON-string arguments. Malformed or
invalid blocks are reported as errors with their position; they are never
silently dropped.

Supported schema keywords: type (object, array, string, number, integer,
boolean, null), properties, required, enum, items. Unknown keywords are ignored.

Run directly for the self-test; a passing run prints MULTI_TOOL_PARSE_PASS.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "null": type(None),
}


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text, as the OpenAI tool_calls format expects
    index: int      # position among all tool_call blocks in the response


@dataclass
class ParseResult:
    calls: List[ToolCall] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _type_ok(value: Any, expected: str) -> bool:
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected in _TYPES:
        if expected == "boolean":
            return isinstance(value, bool)
        return isinstance(value, _TYPES[expected])
    return False


def validate_value(value: Any, schema: Mapping[str, Any], path: str = "arguments") -> List[str]:
    """Validate a value against the schema subset. Returns error strings (empty = valid)."""
    errors: List[str] = []
    expected = schema.get("type")
    if expected is not None:
        allowed = expected if isinstance(expected, list) else [expected]
        if not any(_type_ok(value, t) for t in allowed):
            return [f"{path}: expected {'|'.join(allowed)}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in enum {schema['enum']!r}")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing required field {key!r}")
        for key, sub in schema.get("properties", {}).items():
            if key in value:
                errors.extend(validate_value(value[key], sub, f"{path}.{key}"))
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            errors.extend(validate_value(item, schema["items"], f"{path}[{i}]"))
    return errors


def parse_tool_calls(text: str, tools: Mapping[str, Mapping[str, Any]],
                     id_prefix: str = "call") -> ParseResult:
    """Extract and validate every tool_call block in `text`.

    `tools` maps tool name -> JSON schema of its parameters. A block that names an
    unknown tool, has malformed JSON, is missing name/arguments, or fails schema
    validation is reported in `errors` with its index and is excluded from `calls`.
    """
    result = ParseResult()
    for index, match in enumerate(_BLOCK.finditer(text)):
        body = match.group(1).strip()
        try:
            obj = json.loads(body)
        except json.JSONDecodeError as exc:
            result.errors.append(f"block {index}: malformed JSON ({exc.msg} at col {exc.colno})")
            continue
        if not isinstance(obj, dict):
            result.errors.append(f"block {index}: expected a JSON object")
            continue
        name = obj.get("name")
        if not isinstance(name, str) or not name:
            result.errors.append(f"block {index}: missing tool name")
            continue
        if name not in tools:
            result.errors.append(f"block {index}: unknown tool {name!r}")
            continue
        args: Any = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError as exc:
                result.errors.append(f"block {index}: arguments string is not JSON ({exc.msg})")
                continue
        if not isinstance(args, dict):
            result.errors.append(f"block {index}: arguments must be an object")
            continue
        problems = validate_value(args, tools[name], "arguments")
        if problems:
            result.errors.extend(f"block {index}: {p}" for p in problems)
            continue
        result.calls.append(ToolCall(
            id=f"{id_prefix}_{index}",
            name=name,
            arguments=json.dumps(args, separators=(",", ":"), sort_keys=False),
            index=index,
        ))
    return result


# ---- Self-test --------------------------------------------------------------

_TOOLS: Dict[str, Dict[str, Any]] = {
    "get_weather": {
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["c", "f"]},
        },
        "required": ["city"],
    },
    "set_timer": {
        "type": "object",
        "properties": {
            "seconds": {"type": "integer"},
            "labels": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["seconds"],
    },
}


def _self_test() -> List[str]:
    failures: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Two valid calls in one response, returned in order with ids and JSON arguments.
    text = (
        "Checking both.\n"
        '<tool_call>{"name": "get_weather", "arguments": {"city": "Oslo", "unit": "c"}}</tool_call>\n'
        '<tool_call>{"name": "set_timer", "arguments": {"seconds": 90, "labels": ["tea"]}}</tool_call>'
    )
    r = parse_tool_calls(text, _TOOLS)
    check(r.ok, f"valid pair reported errors: {r.errors}")
    check([c.name for c in r.calls] == ["get_weather", "set_timer"], "call order wrong")
    check(r.calls[0].id == "call_0" and r.calls[1].id == "call_1", "ids wrong")
    check(json.loads(r.calls[1].arguments) == {"seconds": 90, "labels": ["tea"]}, "arguments wrong")
    check(r.calls[0].index == 0 and r.calls[1].index == 1, "index wrong")

    # 2. Arguments given as a JSON string are accepted.
    r = parse_tool_calls(
        '<tool_call>{"name": "get_weather", "arguments": "{\\"city\\": \\"Lima\\"}"}</tool_call>', _TOOLS)
    check(r.ok and json.loads(r.calls[0].arguments) == {"city": "Lima"}, f"string args: {r.errors}")

    # 3. Missing required field, bad enum, and wrong type are each reported, not dropped silently.
    bad = (
        '<tool_call>{"name": "get_weather", "arguments": {"unit": "k"}}</tool_call>'
        '<tool_call>{"name": "set_timer", "arguments": {"seconds": "90"}}</tool_call>'
        '<tool_call>{"name": "set_timer", "arguments": {"seconds": 1.5}}</tool_call>'
    )
    r = parse_tool_calls(bad, _TOOLS)
    check(not r.calls, f"invalid calls should not be returned: {r.calls}")
    check(any("missing required field 'city'" in e for e in r.errors), f"required missing: {r.errors}")
    check(any("not in enum" in e for e in r.errors), f"enum not reported: {r.errors}")
    check(any("expected integer, got str" in e for e in r.errors), f"type not reported: {r.errors}")
    check(any("expected integer, got float" in e for e in r.errors), f"float-as-int not reported: {r.errors}")

    # 4. Malformed JSON, unknown tool, missing name, and non-object body are reported.
    junk = (
        '<tool_call>{"name": "get_weather", "arguments": {city}}</tool_call>'
        '<tool_call>{"name": "launch_missiles", "arguments": {}}</tool_call>'
        '<tool_call>{"arguments": {}}</tool_call>'
        '<tool_call>[1, 2]</tool_call>'
    )
    r = parse_tool_calls(junk, _TOOLS)
    check(not r.calls, "junk produced calls")
    check(any("malformed JSON" in e for e in r.errors), "malformed not reported")
    check(any("unknown tool 'launch_missiles'" in e for e in r.errors), "unknown tool not reported")
    check(any("missing tool name" in e for e in r.errors), "missing name not reported")
    check(any("expected a JSON object" in e for e in r.errors), "non-object not reported")

    # 5. Valid and invalid mixed: valid calls survive, errors keep their true block index.
    mixed = (
        '<tool_call>{"name": "set_timer", "arguments": {"seconds": 5}}</tool_call>'
        '<tool_call>{"name": "set_timer", "arguments": {"seconds": true}}</tool_call>'
        '<tool_call>{"name": "get_weather", "arguments": {"city": "Rome"}}</tool_call>'
    )
    r = parse_tool_calls(mixed, _TOOLS)
    check([c.index for c in r.calls] == [0, 2], f"valid indices wrong: {[c.index for c in r.calls]}")
    check(any(e.startswith("block 1:") for e in r.errors), "error block index wrong")

    # 6. No tool calls: empty result, no errors. Plain text is never a call.
    r = parse_tool_calls("The answer is 42.", _TOOLS)
    check(r.calls == [] and r.errors == [], "plain text should yield nothing")

    # 7. Array item type checking is applied.
    r = parse_tool_calls(
        '<tool_call>{"name": "set_timer", "arguments": {"seconds": 3, "labels": ["a", 7]}}</tool_call>',
        _TOOLS)
    check(not r.calls and any("labels[1]" in e for e in r.errors), f"items not checked: {r.errors}")

    return failures


def main(argv: Optional[Sequence[str]] = None) -> int:
    failures = _self_test()
    if failures:
        for msg in failures:
            print("FAIL:", msg)
        return 1
    print("self-test checks: 7 groups passed")
    print("MULTI_TOOL_PARSE_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
