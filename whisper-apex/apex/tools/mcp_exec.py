"""MCP schema-validated tool execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict


class SchemaValidationError(ValueError):
    """Raised when tool arguments fail JSON Schema validation."""


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    output: Any = None
    error: str | None = None


_TYPE_MAP = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


def validate_against_schema(args: Dict[str, Any], schema: Dict[str, Any]) -> None:
    """Validate `args` against a JSON Schema object."""
    if not isinstance(args, dict):
        raise SchemaValidationError("Arguments must be a JSON object")

    required = schema.get("required", [])
    for req in required:
        if req not in args:
            raise SchemaValidationError(f"Missing required argument: '{req}'")

    props = schema.get("properties", {})
    if schema.get("additionalProperties") is False:
        extra = set(args.keys()) - set(props.keys())
        if extra:
            raise SchemaValidationError(f"Unexpected arguments: {sorted(extra)}")

    for key, val in args.items():
        if key not in props:
            continue
        expected_type = props[key].get("type")
        if expected_type in _TYPE_MAP:
            py_type = _TYPE_MAP[expected_type]
            if expected_type == "integer" and isinstance(val, bool):
                raise SchemaValidationError(f"Argument '{key}' must be integer, got bool")
            if not isinstance(val, py_type):
                raise SchemaValidationError(
                    f"Argument '{key}' must be {expected_type}, got {type(val).__name__}"
                )


def execute_mcp_tool(
    tool_name: str,
    args: Dict[str, Any],
    schema: Dict[str, Any],
    invoker: Callable[[str, Dict[str, Any]], Any],
) -> ToolResult:
    """Validate `args` against `schema` and invoke `tools/call` returning `ToolResult`."""
    try:
        validate_against_schema(args, schema)
    except SchemaValidationError as exc:
        return ToolResult(ok=False, output=None, error=str(exc))

    try:
        res = invoker(tool_name, args)
        return ToolResult(ok=True, output=res, error=None)
    except Exception as exc:
        return ToolResult(ok=False, output=None, error=str(exc))
