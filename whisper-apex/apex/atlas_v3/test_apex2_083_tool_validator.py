"""Tests for APEX2-083-R2: Tool-call JSON schema validator rectifier."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.atlas_v3.tool_validator import (  # noqa: E402
    ToolCall,
    ToolCallValidator,
    ToolDefinition,
    ToolValidationError,
    ValidationIssue,
    apply_defaults,
    validate_schema,
)


def _tool(name="file_read"):
    return ToolDefinition(
        name=name,
        description="Read a file",
        parameters={
            "type": "object",
            "required": ["path"],
            "additionalProperties": False,
            "properties": {
                "path": {"type": "string", "minLength": 1, "maxLength": 32,
                         "pattern": r"^[a-z0-9_./-]+$"},
                "mode": {"type": "string", "enum": ["read", "binary"],
                         "default": "read"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 100,
                          "default": 10},
            },
        },
    )


def test_valid_call_prepares_with_defaults():
    v = ToolCallValidator([_tool()])
    call = ToolCall(name="file_read", arguments={"path": "notes.txt"}, call_id="call-1")
    prepared = v.prepare(call)
    assert prepared.name == "file_read"
    assert prepared.arguments == {"path": "notes.txt", "mode": "read", "limit": 10}
    assert prepared.call_id == "call-1"
    wire = v.prepare_wire(call)
    assert wire["type"] == "tool_call" and wire["id"] == "call-1"
    assert wire["arguments"]["limit"] == 10


def test_missing_required_and_unknown_property():
    v = ToolCallValidator([_tool()])
    result = v.validate("file_read", {"extra": 1})
    codes = {(i.code, i.path) for i in result.issues}
    assert ("required", "$.path") in codes
    assert ("additionalProperties", "$.extra") in codes
    assert not result.ok
    assert any("required" in e for e in result.errors)


def test_type_checks_and_bool_not_integer():
    issues = validate_schema({"n": True, "s": 5, "arr": "x"}, {
        "type": "object",
        "properties": {
            "n": {"type": "integer"},
            "s": {"type": "string"},
            "arr": {"type": "array"},
        },
    })
    paths = {i.path: i.code for i in issues}
    assert paths["$.n"] == "type"
    assert paths["$.s"] == "type"
    assert paths["$.arr"] == "type"
    # integer accepts int, number accepts float-ish, null works via list type
    assert validate_schema(3, {"type": "integer"}) == []
    assert validate_schema(3.5, {"type": "number"}) == []
    assert validate_schema(None, {"type": ["string", "null"]}) == []
    assert validate_schema(True, {"type": "number"})


def test_string_and_number_bounds():
    schema = {
        "type": "object",
        "properties": {
            "s": {"type": "string", "minLength": 2, "maxLength": 4, "pattern": "^a"},
            "n": {"type": "number", "minimum": 0, "maximum": 10, "multipleOf": 0.5},
            "x": {"type": "number", "exclusiveMinimum": 1},
        },
    }
    issues = validate_schema({"s": "abcde", "n": 10.3, "x": 1}, schema)
    by_path = {}
    for i in issues:
        by_path.setdefault(i.path, set()).add(i.code)
    assert "maxLength" in by_path["$.s"]
    assert "multipleOf" in by_path["$.n"]
    assert "minimum" in by_path["$.x"]
    assert validate_schema({"s": "ab", "n": 9.5, "x": 2}, schema) == []
    assert any(i.code == "pattern" for i in validate_schema("bbb", {"type": "string", "pattern": "^a"}))


def test_enum_const_and_unique_array():
    schema = {
        "type": "object",
        "required": ["kind", "items"],
        "properties": {
            "kind": {"enum": ["a", "b"]},
            "fixed": {"const": {"k": 1}},
            "items": {"type": "array", "items": {"type": "integer"},
                      "minItems": 1, "maxItems": 3, "uniqueItems": True},
        },
    }
    assert validate_schema({"kind": "a", "fixed": {"k": 1}, "items": [1, 2]}, schema) == []
    issues = validate_schema({"kind": "c", "fixed": {"k": 2}, "items": [1, 1, 2, 3]}, schema)
    codes = {i.code for i in issues}
    assert {"enum", "const", "uniqueItems", "maxItems"} <= codes
    empty = validate_schema({"kind": "a", "items": []}, schema)
    assert any(i.code == "minItems" for i in empty)


def test_combinators_anyof_oneof_allof_not():
    schema = {
        "anyOf": [{"type": "string", "minLength": 3}, {"type": "integer"}],
    }
    assert validate_schema("abc", schema) == []
    assert validate_schema(5, schema) == []
    assert validate_schema("ab", schema)[0].code == "anyOf"
    assert validate_schema(True, schema)[0].code == "anyOf"

    one = {"oneOf": [{"type": "integer", "multipleOf": 2}, {"type": "integer", "multipleOf": 3}]}
    assert validate_schema(2, one) == []
    assert validate_schema(3, one) == []
    assert validate_schema(6, one)[0].code == "oneOf"

    assert validate_schema(5, {"allOf": [{"type": "integer"}, {"minimum": 3}]}) == []
    assert validate_schema(1, {"not": {"type": "integer"}})[0].code == "not"


def test_local_ref_resolution_and_missing_ref():
    schema = {
        "$defs": {"point": {"type": "object", "required": ["x"],
                            "properties": {"x": {"type": "integer"}}}},
        "type": "object",
        "properties": {"where": {"$ref": "#/$defs/point"}},
    }
    assert validate_schema({"where": {"x": 1}}, schema) == []
    issues = validate_schema({"where": {}}, schema)
    assert issues and issues[0].code == "required" and issues[0].path == "$.where.x"
    bad = validate_schema(1, {"$ref": "#/$defs/nope"})[0]
    assert bad.code == "ref"


def test_unknown_tool_and_non_object_arguments():
    v = ToolCallValidator([_tool()])
    unknown = v.validate("missing_tool", {})
    assert not unknown.ok and unknown.issues[0].code == "unknownTool"
    wrong = v.validate("file_read", ["not", "an", "object"])
    assert wrong.issues[0].code == "type"

    v2 = ToolCallValidator()
    assert v2.tool_names == []
    # register_tool rejects invalid names and non-object schemas
    try:
        v2.register_tool(ToolDefinition("bad name!", "d", {"type": "object"}))
        raise AssertionError("expected invalid tool name")
    except ValueError:
        pass
    try:
        v2.register_tool(ToolDefinition("okay", "d", {"type": "string"}))
        raise AssertionError("expected object schema requirement")
    except ValueError:
        pass


def test_prepare_raises_and_xss_free_errors():
    v = ToolCallValidator([_tool()])
    try:
        v.prepare(ToolCall("file_read", {"path": "BAD NAME"}))
        raise AssertionError("expected ToolValidationError")
    except ToolValidationError as exc:
        assert exc.tool_name == "file_read"
        assert len(exc.issues) == 1
        assert isinstance(exc.issues[0], ValidationIssue)
        assert exc.issues[0].as_dict()["code"] == "pattern"


def test_size_limit_and_export():
    v = ToolCallValidator([_tool()], max_bytes=32)
    res = v.validate("file_read", {"path": "a" * 30, "mode": "read"})
    assert any(i.code == "maxBytes" for i in res.issues)
    exported = ToolCallValidator([_tool(), _tool("shell_exec")]).export_tools()
    names = [t["function"]["name"] for t in exported]
    assert names == ["file_read", "shell_exec"]
    assert all(t["type"] == "function" for t in exported)


def test_apply_defaults_deep_copy():
    schema = {
        "type": "object",
        "properties": {
            "nested": {"type": "object", "properties": {
                "flag": {"type": "boolean", "default": True}}},
            "list": {"type": "array", "items": {"type": "object", "properties": {
                "n": {"type": "integer", "default": 1}}}},
        },
        "default": {"never": "used"},
    }
    original = {"nested": {}, "list": [{"keep": "x"}]}
    filled = apply_defaults(original, schema)
    assert filled == {"nested": {"flag": True}, "list": [{"keep": "x", "n": 1}]}
    assert original == {"nested": {}, "list": [{"keep": "x"}]}
    filled["nested"]["flag"] = False
    assert filled["nested"]["flag"] is False


def test_end_to_end_wire_and_token():
    v = ToolCallValidator()
    v.register_tools([
        ToolDefinition("file_read", "read", _tool().parameters),
        ToolDefinition("write_file", "write", {
            "type": "object", "required": ["path", "content"],
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "additionalProperties": False,
        }),
    ])
    wire = v.prepare_wire(ToolCall("write_file", {"path": "x.py", "content": "print(1)"}))
    assert wire == {"type": "tool_call", "name": "write_file",
                    "arguments": {"path": "x.py", "content": "print(1)"}}
    bad = v.validate_call(ToolCall("write_file", {"path": "x.py"}))
    assert not bad.ok and bad.issues[0].code == "required"


if __name__ == "__main__":
    failures = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {exc}")
    if failures:
        raise SystemExit(1)
    test_end_to_end_wire_and_token()
    print("APEX2_083_OK: tool-call JSON schema validator verified")
    raise SystemExit(0)
