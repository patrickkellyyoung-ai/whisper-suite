"""Tool-call JSON schema validator before sending to ATLAS v3 (APEX2-083-R2).

APEX Studio lets personas call tools. Before a tool call leaves the UI it is
checked against the tool's declared JSON schema so malformed arguments never
reach ATLAS v3. This module implements a dependency-free validator for the
JSON-Schema subset used by tool definitions:

  * ``type`` (string or list), ``enum``, ``const``
  * ``required``, ``properties``, ``additionalProperties``
  * ``items``, ``minItems``, ``maxItems``, ``uniqueItems``
  * ``minLength``, ``maxLength``, ``pattern``
  * ``minimum``, ``maximum``, ``exclusiveMinimum``, ``exclusiveMaximum``,
    ``multipleOf``
  * ``anyOf``, ``oneOf``, ``allOf``, ``not``
  * local ``$ref`` (``#/$defs/...`` / ``#/definitions/...``)
  * ``default`` filling via :func:`apply_defaults`

``ToolCallValidator`` holds a registry of tool definitions, validates a call
before dispatch, and serialises the checked call into the wire shape ATLAS v3
expects. Validation never partially mutates the caller's arguments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

MAX_REF_DEPTH = 64
DEFAULT_MAX_BYTES = 256 * 1024

ISSUE_REQUIRED = "required"
ISSUE_TYPE = "type"
ISSUE_ENUM = "enum"
ISSUE_CONST = "const"
ISSUE_MINIMUM = "minimum"
ISSUE_MAXIMUM = "maximum"
ISSUE_MULTIPLE_OF = "multipleOf"
ISSUE_MIN_LENGTH = "minLength"
ISSUE_MAX_LENGTH = "maxLength"
ISSUE_PATTERN = "pattern"
ISSUE_MIN_ITEMS = "minItems"
ISSUE_MAX_ITEMS = "maxItems"
ISSUE_UNIQUE_ITEMS = "uniqueItems"
ISSUE_ADDITIONAL = "additionalProperties"
ISSUE_ANY_OF = "anyOf"
ISSUE_ONE_OF = "oneOf"
ISSUE_ALL_OF = "allOf"
ISSUE_NOT = "not"
ISSUE_REF = "ref"
ISSUE_FALSE_SCHEMA = "false_schema"
ISSUE_TOO_LARGE = "maxBytes"
ISSUE_UNKNOWN_TOOL = "unknownTool"


class ToolValidationError(Exception):
    """Raised when a blocking tool call fails validation."""

    def __init__(self, tool_name: str, issues: Sequence["ValidationIssue"]):
        self.tool_name = tool_name
        self.issues = list(issues)
        detail = "; ".join(f"{i.path}: {i.message}" for i in self.issues[:6])
        super().__init__(f"tool call '{tool_name}' rejected: {detail}")


@dataclass(frozen=True)
class ValidationIssue:
    path: str
    code: str
    message: str

    def as_dict(self) -> Dict[str, str]:
        return {"path": self.path, "code": self.code, "message": self.message}


@dataclass(frozen=True)
class ValidationResult:
    tool_name: str
    ok: bool
    issues: Tuple[ValidationIssue, ...] = ()

    @property
    def errors(self) -> List[str]:
        return [f"{i.path}: {i.message}" for i in self.issues]

    def raise_for_status(self) -> None:
        if not self.ok:
            raise ToolValidationError(self.tool_name, self.issues)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "tool": self.tool_name,
            "ok": self.ok,
            "issues": [i.as_dict() for i in self.issues],
        }


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: Mapping[str, Any]

    def as_openai_tool(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.parameters),
            },
        }


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: Mapping[str, Any]
    call_id: Optional[str] = None

    def as_wire(self) -> Dict[str, Any]:
        wire: Dict[str, Any] = {
            "type": "tool_call",
            "name": self.name,
            "arguments": dict(self.arguments),
        }
        if self.call_id is not None:
            wire["id"] = self.call_id
        return wire


def _json_type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (list, tuple)):
        return "array"
    if isinstance(value, Mapping):
        return "object"
    return type(value).__name__


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, (list, tuple))
    if expected == "object":
        return isinstance(value, Mapping)
    return False


def _resolve_ref(root: Mapping[str, Any], ref: str) -> Optional[Mapping[str, Any]]:
    if not isinstance(ref, str) or not ref.startswith("#"):
        return None
    pointer = ref[1:]
    if pointer in ("", "/"):
        return root
    if not pointer.startswith("/"):
        return None
    node: Any = root
    for raw in pointer[1:].split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, Mapping) and token in node:
            node = node[token]
        elif isinstance(node, (list, tuple)) and token.isdigit():
            idx = int(token)
            if idx >= len(node):
                return None
            node = node[idx]
        else:
            return None
    return node if isinstance(node, Mapping) else None


def _child_path(path: str, key: Any) -> str:
    if isinstance(key, int):
        return f"{path}[{key}]"
    return f"{path}.{key}"


def _validate(
    value: Any,
    schema: Any,
    root: Mapping[str, Any],
    path: str,
    issues: List[ValidationIssue],
    depth: int,
) -> None:
    if depth > MAX_REF_DEPTH:
        issues.append(ValidationIssue(path, ISSUE_REF, "schema nesting too deep"))
        return
    if schema is True or schema == {}:
        return
    if schema is False:
        issues.append(ValidationIssue(path, ISSUE_FALSE_SCHEMA, "value is not allowed here"))
        return
    if not isinstance(schema, Mapping):
        issues.append(ValidationIssue(path, "schema", "schema must be an object or boolean"))
        return

    ref = schema.get("$ref")
    if isinstance(ref, str):
        target = _resolve_ref(root, ref)
        if target is None:
            issues.append(ValidationIssue(path, ISSUE_REF, f"unresolvable $ref '{ref}'"))
        else:
            _validate(value, target, root, path, issues, depth + 1)
        return

    expected = schema.get("type")
    if expected is not None:
        allowed = [expected] if isinstance(expected, str) else list(expected)
        if not any(_matches_type(value, t) for t in allowed):
            issues.append(ValidationIssue(
                path, ISSUE_TYPE,
                f"expected {'|'.join(allowed)}, got {_json_type_name(value)}",
            ))
            return

    if "const" in schema:
        if not _json_equal(value, schema["const"]):
            issues.append(ValidationIssue(path, ISSUE_CONST, f"must equal {schema['const']!r}"))

    if "enum" in schema:
        options = list(schema["enum"])
        if not any(_json_equal(value, option) for option in options):
            issues.append(ValidationIssue(path, ISSUE_ENUM, f"must be one of {options!r}"))

    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            issues.append(ValidationIssue(
                path, ISSUE_MIN_LENGTH, f"shorter than {schema['minLength']} chars"))
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            issues.append(ValidationIssue(
                path, ISSUE_MAX_LENGTH, f"longer than {schema['maxLength']} chars"))
        pattern = schema.get("pattern")
        if isinstance(pattern, str) and re.search(pattern, value) is None:
            issues.append(ValidationIssue(
                path, ISSUE_PATTERN, f"does not match pattern {pattern!r}"))

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        _validate_number(value, schema, path, issues)

    if isinstance(value, (list, tuple)):
        _validate_array(value, schema, root, path, issues, depth)

    if isinstance(value, Mapping):
        _validate_object(value, schema, root, path, issues, depth)

    _validate_combinators(value, schema, root, path, issues, depth)


def _json_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _validate_number(value: Any, schema: Mapping[str, Any],
                     path: str, issues: List[ValidationIssue]) -> None:
    if "minimum" in schema:
        bound = schema["minimum"]
        if schema.get("exclusiveMinimum") is True:
            if value <= bound:
                issues.append(ValidationIssue(
                    path, ISSUE_MINIMUM, f"must be > {bound}"))
        elif value < bound:
            issues.append(ValidationIssue(
                path, ISSUE_MINIMUM, f"must be >= {bound}"))
    if "maximum" in schema:
        bound = schema["maximum"]
        if schema.get("exclusiveMaximum") is True:
            if value >= bound:
                issues.append(ValidationIssue(
                    path, ISSUE_MAXIMUM, f"must be < {bound}"))
        elif value > bound:
            issues.append(ValidationIssue(
                path, ISSUE_MAXIMUM, f"must be <= {bound}"))
    if isinstance(schema.get("exclusiveMinimum"), (int, float)) and not isinstance(
            schema.get("exclusiveMinimum"), bool):
        if value <= schema["exclusiveMinimum"]:
            issues.append(ValidationIssue(
                path, ISSUE_MINIMUM, f"must be > {schema['exclusiveMinimum']}"))
    if isinstance(schema.get("exclusiveMaximum"), (int, float)) and not isinstance(
            schema.get("exclusiveMaximum"), bool):
        if value >= schema["exclusiveMaximum"]:
            issues.append(ValidationIssue(
                path, ISSUE_MAXIMUM, f"must be < {schema['exclusiveMaximum']}"))
    step = schema.get("multipleOf")
    if isinstance(step, (int, float)) and step > 0:
        quotient = value / step
        if abs(quotient - round(quotient)) > 1e-9:
            issues.append(ValidationIssue(
                path, ISSUE_MULTIPLE_OF, f"must be a multiple of {step}"))


def _validate_array(value: Sequence[Any], schema: Mapping[str, Any],
                    root: Mapping[str, Any], path: str,
                    issues: List[ValidationIssue], depth: int) -> None:
    if "minItems" in schema and len(value) < int(schema["minItems"]):
        issues.append(ValidationIssue(
            path, ISSUE_MIN_ITEMS, f"needs at least {schema['minItems']} items"))
    if "maxItems" in schema and len(value) > int(schema["maxItems"]):
        issues.append(ValidationIssue(
            path, ISSUE_MAX_ITEMS, f"allows at most {schema['maxItems']} items"))
    if schema.get("uniqueItems") is True:
        seen: List[Any] = []
        for item in value:
            if any(_json_equal(item, prev) for prev in seen):
                issues.append(ValidationIssue(
                    path, ISSUE_UNIQUE_ITEMS, "items must be unique"))
                break
            seen.append(item)
    items = schema.get("items")
    if isinstance(items, Mapping) or isinstance(items, bool):
        for idx, item in enumerate(value):
            _validate(item, items, root, _child_path(path, idx), issues, depth + 1)
    elif isinstance(items, (list, tuple)):
        for idx, item_schema in enumerate(items):
            if idx < len(value):
                _validate(value[idx], item_schema, root, _child_path(path, idx),
                          issues, depth + 1)
        extra = schema.get("additionalItems", True)
        if extra is False:
            for idx in range(len(items), len(value)):
                issues.append(ValidationIssue(
                    _child_path(path, idx), ISSUE_ADDITIONAL,
                    "additional items are not allowed"))
        elif isinstance(extra, Mapping):
            for idx in range(len(items), len(value)):
                _validate(value[idx], extra, root, _child_path(path, idx),
                          issues, depth + 1)


def _validate_object(value: Mapping[str, Any], schema: Mapping[str, Any],
                     root: Mapping[str, Any], path: str,
                     issues: List[ValidationIssue], depth: int) -> None:
    properties = schema.get("properties")
    props = properties if isinstance(properties, Mapping) else {}
    for key in schema.get("required", []) or []:
        if key not in value:
            issues.append(ValidationIssue(
                _child_path(path, key), ISSUE_REQUIRED, "is required"))
    additional = schema.get("additionalProperties", True)
    for key, item in value.items():
        key_path = _child_path(path, key)
        if key in props:
            _validate(item, props[key], root, key_path, issues, depth + 1)
        elif additional is False:
            issues.append(ValidationIssue(
                key_path, ISSUE_ADDITIONAL, "unknown property not allowed"))
        elif isinstance(additional, Mapping):
            _validate(item, additional, root, key_path, issues, depth + 1)
    if "minProperties" in schema and len(value) < int(schema["minProperties"]):
        issues.append(ValidationIssue(
            path, "minProperties", f"needs at least {schema['minProperties']} properties"))
    if "maxProperties" in schema and len(value) > int(schema["maxProperties"]):
        issues.append(ValidationIssue(
            path, "maxProperties", f"allows at most {schema['maxProperties']} properties"))


def _validate_combinators(value: Any, schema: Mapping[str, Any],
                          root: Mapping[str, Any], path: str,
                          issues: List[ValidationIssue], depth: int) -> None:
    if isinstance(schema.get("allOf"), (list, tuple)):
        for branch in schema["allOf"]:
            _validate(value, branch, root, path, issues, depth + 1)
    if isinstance(schema.get("anyOf"), (list, tuple)):
        branch_issues = []
        matched = False
        for branch in schema["anyOf"]:
            local: List[ValidationIssue] = []
            _validate(value, branch, root, path, local, depth + 1)
            if not local:
                matched = True
                break
            branch_issues.append(local)
        if not matched:
            issues.append(ValidationIssue(path, ISSUE_ANY_OF, "does not match any allowed schema"))
    if isinstance(schema.get("oneOf"), (list, tuple)):
        matches = 0
        for branch in schema["oneOf"]:
            local = []
            _validate(value, branch, root, path, local, depth + 1)
            if not local:
                matches += 1
        if matches != 1:
            issues.append(ValidationIssue(
                path, ISSUE_ONE_OF, f"must match exactly one schema (matched {matches})"))
    if "not" in schema:
        local = []
        _validate(value, schema["not"], root, path, local, depth + 1)
        if not local:
            issues.append(ValidationIssue(path, ISSUE_NOT, "matches a forbidden schema"))


def validate_schema(instance: Any, schema: Mapping[str, Any]) -> List[ValidationIssue]:
    """Validate ``instance`` against a JSON schema, returning all issues found."""
    if not isinstance(schema, Mapping):
        return [ValidationIssue("$", "schema", "root schema must be an object")]
    issues: List[ValidationIssue] = []
    _validate(instance, schema, schema, "$", issues, 0)
    return issues


def apply_defaults(instance: Any, schema: Mapping[str, Any]) -> Any:
    """Return a deep copy of ``instance`` with schema ``default`` values filled in.

    Only object properties and their nested objects receive defaults; arrays are
    copied elementwise without inventing new items.
    """
    if not isinstance(schema, Mapping):
        return _deepcopy(instance)
    ref = schema.get("$ref")
    if isinstance(ref, str):
        target = _resolve_ref(schema, ref)
        if target is not None:
            return apply_defaults(instance, target)
    if isinstance(instance, Mapping):
        props = schema.get("properties")
        props = props if isinstance(props, Mapping) else {}
        result: Dict[str, Any] = {}
        for key, value in instance.items():
            if key in props and isinstance(props[key], Mapping):
                result[key] = apply_defaults(value, props[key])
            else:
                result[key] = _deepcopy(value)
        for key, prop_schema in props.items():
            if key not in result and isinstance(prop_schema, Mapping) and "default" in prop_schema:
                result[key] = _deepcopy(prop_schema["default"])
        return result
    if isinstance(instance, (list, tuple)):
        items = schema.get("items")
        if isinstance(items, Mapping):
            return [apply_defaults(item, items) for item in instance]
        return [_deepcopy(item) for item in instance]
    return _deepcopy(instance)


def _deepcopy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _deepcopy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_deepcopy(v) for v in value]
    return value


class ToolCallValidator:
    """Registry of tool definitions plus pre-dispatch validation for ATLAS v3."""

    def __init__(self, tools: Optional[Iterable[ToolDefinition]] = None,
                 max_bytes: int = DEFAULT_MAX_BYTES):
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.max_bytes = int(max_bytes)
        self._tools: Dict[str, ToolDefinition] = {}
        for tool in tools or ():
            self.register_tool(tool)

    def register_tool(self, tool: ToolDefinition) -> None:
        if not isinstance(tool, ToolDefinition):
            raise TypeError("tool must be a ToolDefinition")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}", tool.name):
            raise ValueError(f"invalid tool name: {tool.name!r}")
        schema = tool.parameters
        if not isinstance(schema, Mapping) or schema.get("type") != "object":
            raise ValueError("tool parameters must be an object schema")
        self._tools[tool.name] = tool

    def register_tools(self, tools: Iterable[ToolDefinition]) -> None:
        for tool in tools:
            self.register_tool(tool)

    @property
    def tool_names(self) -> List[str]:
        return sorted(self._tools)

    def get_tool(self, name: str) -> Optional[ToolDefinition]:
        return self._tools.get(name)

    def validate(self, tool_name: str, arguments: Any) -> ValidationResult:
        tool = self._tools.get(tool_name)
        if tool is None:
            return ValidationResult(tool_name, False, (
                ValidationIssue("$", ISSUE_UNKNOWN_TOOL, f"no tool named '{tool_name}'"),
            ))
        if not isinstance(arguments, Mapping):
            return ValidationResult(tool_name, False, (
                ValidationIssue("$", ISSUE_TYPE,
                                f"arguments must be an object, got {_json_type_name(arguments)}"),
            ))
        issues = validate_schema(arguments, tool.parameters)
        size_issue = self._check_size(arguments)
        if size_issue is not None:
            issues.append(size_issue)
        return ValidationResult(tool_name, not issues, tuple(issues))

    def validate_call(self, call: ToolCall) -> ValidationResult:
        return self.validate(call.name, call.arguments)

    def prepare(self, call: ToolCall) -> ToolCall:
        """Validate a call, fill schema defaults, and return a wire-ready ToolCall."""
        result = self.validate_call(call)
        result.raise_for_status()
        tool = self._tools[call.name]
        filled = apply_defaults(dict(call.arguments), tool.parameters)
        return ToolCall(name=call.name, arguments=filled, call_id=call.call_id)

    def prepare_wire(self, call: ToolCall) -> Dict[str, Any]:
        """Validate and return the dictionary payload sent to ATLAS v3."""
        return self.prepare(call).as_wire()

    def export_tools(self) -> List[Dict[str, Any]]:
        return [self._tools[name].as_openai_tool() for name in self.tool_names]

    def _check_size(self, arguments: Mapping[str, Any]) -> Optional[ValidationIssue]:
        try:
            encoded = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            return ValidationIssue("$", ISSUE_TYPE, f"arguments are not JSON-serialisable: {exc}")
        size = len(encoded.encode("utf-8"))
        if size > self.max_bytes:
            return ValidationIssue(
                "$", ISSUE_TOO_LARGE,
                f"serialised arguments are {size} bytes (limit {self.max_bytes})")
        return None


def _demo_tools() -> List[ToolDefinition]:
    return [
        ToolDefinition(
            name="file_read",
            description="Read a UTF-8 text file from the workspace.",
            parameters={
                "type": "object",
                "required": ["path"],
                "additionalProperties": False,
                "properties": {
                    "path": {"type": "string", "minLength": 1, "maxLength": 512},
                    "encoding": {"type": "string", "enum": ["utf-8", "ascii"],
                                 "default": "utf-8"},
                    "offset": {"type": "integer", "minimum": 0, "default": 0},
                },
            },
        ),
        ToolDefinition(
            name="shell_exec",
            description="Run a command inside the workspace sandbox.",
            parameters={
                "type": "object",
                "required": ["command"],
                "additionalProperties": False,
                "properties": {
                    "command": {"type": "string", "minLength": 1, "maxLength": 2048},
                    "timeout_s": {"type": "number", "minimum": 0.1, "maximum": 300,
                                  "default": 30},
                },
            },
        ),
    ]


def main() -> int:
    """Run the APEX2-083-R2 test suite and print the pass token on success."""
    import subprocess
    import sys
    from pathlib import Path

    suite = Path(__file__).resolve().parent / "test_apex2_083_tool_validator.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-800:])
    if res.returncode != 0:
        print(res.stderr[-800:], file=sys.stderr)
        return 1
    print("APEX2_083_OK: tool-call JSON schema validator verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
