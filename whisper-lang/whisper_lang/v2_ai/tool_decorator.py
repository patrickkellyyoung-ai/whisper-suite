"""Agent tool-binding decorator ``@tool`` with auto-schema generation (WHISP2-012).

Whisper Lang v2.0 AI-Native Pillar 1: native tool bindings for agents.

Decorating a Python function with ``@tool`` keeps the function directly
callable while attaching a generated JSON-Schema description of its parameters
built from the signature, type annotations, defaults and docstring:

    @tool(description="Create a maintenance task")
    def create_task(title: str, priority: int, expedited: bool = False) -> dict:
        '''Create a task.

        Args:
            title: Short task title.
            priority: 1 (low) .. 5 (urgent).
            expedited: Skip the queue when true.
        '''
        ...

    create_task.to_openai_tool()
    create_task.to_anthropic_tool()

Supported annotations: ``str, int, float, bool, None, Any, list[T], tuple[...],
dict[str, T], set[T], Optional[T], Union[...], Literal[...], Enum`` and
``Annotated[T, "description"]``. Unsupported annotations raise
:class:`ToolSchemaError` instead of producing a wrong schema.
"""
from __future__ import annotations

import collections.abc as cabc
from dataclasses import dataclass, field
import enum
import inspect
import json
import re
import sys
import types
import typing
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, get_args, get_origin

PASS_TOKEN = "WHISP2_012_OK"

TOOL_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")


class ToolSchemaError(ValueError):
    """Raised when a function cannot be converted into a tool schema."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: Dict[str, Any]
    func: Callable[..., Any] = field(repr=False, compare=False)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": json.loads(json.dumps(self.parameters)),
        }

    def to_openai_tool(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": json.loads(json.dumps(self.parameters)),
            },
        }

    def to_anthropic_tool(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": json.loads(json.dumps(self.parameters)),
        }

    def to_mcp_tool(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": json.loads(json.dumps(self.parameters)),
        }


TOOL_REGISTRY: Dict[str, ToolSpec] = {}


def _schema_error(func_name: str, message: str) -> ToolSchemaError:
    return ToolSchemaError(f"tool {func_name!r}: {message}")


def _dedupe_schemas(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out: List[Dict[str, Any]] = []
    for item in items:
        key = json.dumps(item, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def annotation_to_schema(annotation: Any, func_name: str = "<function>") -> Dict[str, Any]:
    """Convert a Python type annotation into a JSON Schema fragment."""
    if annotation is inspect.Parameter.empty:
        return {}
    if annotation is None or annotation is type(None):
        return {"type": "null"}
    if annotation is Any or annotation is typing.Any:
        return {}
    if annotation is bool:
        return {"type": "boolean"}
    if annotation is int:
        return {"type": "integer"}
    if annotation is float:
        return {"type": "number"}
    if annotation is str:
        return {"type": "string"}
    if annotation is list:
        return {"type": "array"}
    if annotation is dict:
        return {"type": "object"}
    if annotation is tuple:
        return {"type": "array"}

    origin = get_origin(annotation)
    args = get_args(annotation)

    if origin is typing.Annotated:
        if not args:
            return {}
        base = annotation_to_schema(args[0], func_name)
        for meta in args[1:]:
            if isinstance(meta, str):
                base = {**base, "description": meta}
                break
        return base

    if origin in (typing.Union, types.UnionType):
        options = _dedupe_schemas([annotation_to_schema(a, func_name) for a in args])
        if len(options) == 1:
            return options[0]
        # Optional[T] becomes anyOf [T, null] for clarity across validators.
        return {"anyOf": options}

    if origin is typing.Literal:
        values = list(args)
        if not values:
            raise _schema_error(func_name, "Literal[] needs at least one value")
        schema: Dict[str, Any] = {"enum": values}
        inferred = {_infer_json_type(v) for v in values}
        if len(inferred) == 1 and None not in inferred:
            schema["type"] = next(iter(inferred))
        return schema

    if origin in (list, typing.List, cabc.Sequence, cabc.MutableSequence, cabc.Iterable):
        if args:
            return {"type": "array", "items": annotation_to_schema(args[0], func_name)}
        return {"type": "array"}

    if origin in (set, frozenset, cabc.Set, cabc.MutableSet):
        item = annotation_to_schema(args[0], func_name) if args else {}
        return {"type": "array", "items": item, "uniqueItems": True}

    if origin in (tuple, typing.Tuple):
        if not args:
            return {"type": "array"}
        if len(args) == 2 and args[1] is Ellipsis:
            return {"type": "array", "items": annotation_to_schema(args[0], func_name)}
        prefix = [annotation_to_schema(a, func_name) for a in args]
        return {
            "type": "array",
            "prefixItems": prefix,
            "minItems": len(prefix),
            "maxItems": len(prefix),
        }

    if origin in (dict, typing.Dict, cabc.Mapping, cabc.MutableMapping):
        if args:
            key_type, value_type = args
            if key_type not in (str, Any, typing.Any):
                raise _schema_error(
                    func_name, f"dict keys must be str for JSON objects, got {key_type!r}")
            return {"type": "object",
                    "additionalProperties": annotation_to_schema(value_type, func_name)}
        return {"type": "object"}

    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        values = [member.value for member in annotation]
        schema = {"enum": values}
        inferred = {_infer_json_type(v) for v in values}
        if len(inferred) == 1 and None not in inferred:
            schema["type"] = next(iter(inferred))
        return schema

    raise _schema_error(func_name, f"unsupported annotation {annotation!r}")


def _infer_json_type(value: Any) -> Optional[str]:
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
    if isinstance(value, dict):
        return "object"
    return None


def parse_docstring(doc: Optional[str]) -> Tuple[str, Dict[str, str]]:
    """Extract (summary, param descriptions) from a Google-style docstring."""
    if not doc:
        return "", {}
    lines = inspect.cleandoc(doc).splitlines()
    summary_lines: List[str] = []
    param_descs: Dict[str, str] = {}
    in_args = False
    in_summary = True
    current: Optional[str] = None
    for raw in lines:
        stripped = raw.strip()
        if not in_args:
            if stripped.lower().rstrip(":") in ("args", "arguments", "parameters", "params"):
                in_args = True
                in_summary = False
                continue
            if in_summary:
                if stripped == "":
                    if summary_lines:
                        in_summary = False
                    continue
                summary_lines.append(stripped)
            continue
        # Inside Args: section
        if stripped == "":
            continue
        if stripped.lower().rstrip(":") in ("returns", "return", "raises", "yields",
                                             "examples", "example", "note", "notes"):
            break
        match = re.match(r"^(\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$", stripped)
        if match and len(raw) - len(raw.lstrip()) <= 8:
            current = match.group(1)
            param_descs[current] = match.group(2).strip()
        elif current is not None:
            param_descs[current] = (param_descs[current] + " " + stripped).strip()
    return " ".join(summary_lines).strip(), {k: v for k, v in param_descs.items() if v}


def _type_hints(func: Callable[..., Any], func_name: str) -> Dict[str, Any]:
    try:
        return typing.get_type_hints(func, include_extras=True)
    except Exception as exc:  # noqa: BLE001
        raise _schema_error(func_name, f"cannot resolve type annotations: {exc}") from exc


def build_tool_schema(func: Callable[..., Any], *, name: Optional[str] = None,
                      description: Optional[str] = None,
                      strict: bool = True) -> Dict[str, Any]:
    """Generate a JSON Schema object for ``func``'s callable parameters."""
    if not callable(func):
        raise ToolSchemaError("tool target must be callable")
    func_name = getattr(func, "__name__", repr(func))
    tool_name = name or func_name
    if not isinstance(tool_name, str) or not TOOL_NAME_RE.match(tool_name):
        raise _schema_error(func_name, f"invalid tool name {tool_name!r}")

    try:
        signature = inspect.signature(func)
    except (TypeError, ValueError) as exc:
        raise _schema_error(func_name, f"no inspectable signature: {exc}") from exc

    summary, param_docs = parse_docstring(inspect.getdoc(func))
    final_description = description if description is not None else summary
    hints = _type_hints(func, func_name)

    properties: Dict[str, Any] = {}
    required: List[str] = []
    for param_name, parameter in signature.parameters.items():
        if parameter.kind in (inspect.Parameter.VAR_POSITIONAL,
                              inspect.Parameter.VAR_KEYWORD):
            raise _schema_error(
                func_name, f"variadic parameter '*{param_name}' is not supported in tools")
        if parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
            raise _schema_error(
                func_name, f"positional-only parameter {param_name!r} is not supported")
        annotation = hints.get(param_name, parameter.annotation)
        if annotation is inspect.Parameter.empty:
            prop: Dict[str, Any] = {}
        else:
            prop = annotation_to_schema(annotation, tool_name)
        prop = dict(prop)
        if param_name in param_docs:
            prop["description"] = param_docs[param_name]
        if parameter.default is not inspect.Parameter.empty:
            try:
                json.dumps(parameter.default)
                prop["default"] = parameter.default
            except (TypeError, ValueError):
                pass
        else:
            required.append(param_name)
        properties[param_name] = prop

    schema: Dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "required": required,
    }
    if not properties:
        schema["properties"] = {}
    if strict:
        schema["additionalProperties"] = False
    return {
        "name": tool_name,
        "description": final_description or "",
        "parameters": schema,
    }


def tool(func: Optional[Callable[..., Any]] = None, *,
         name: Optional[str] = None,
         description: Optional[str] = None,
         strict: bool = True,
         register: bool = True,
         registry: Optional[Dict[str, ToolSpec]] = None,
         overwrite: bool = False):
    """Decorate a function as an agent tool with an auto-generated schema.

    Works both bare (``@tool``) and called (``@tool(description=...)``). The
    wrapped function stays callable and exposes ``to_openai_tool()``,
    ``to_anthropic_tool()``, ``to_mcp_tool()`` and ``tool_spec``.
    """
    def decorate(target: Callable[..., Any]) -> Callable[..., Any]:
        built = build_tool_schema(target, name=name, description=description,
                                  strict=strict)
        spec = ToolSpec(
            name=built["name"],
            description=built["description"],
            parameters=built["parameters"],
            func=target,
        )
        target_registry = TOOL_REGISTRY if registry is None else registry
        if register:
            if spec.name in target_registry and not overwrite:
                raise ToolSchemaError(
                    f"tool {spec.name!r} is already registered; pass overwrite=True")

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return target(*args, **kwargs)

        wrapper.__name__ = getattr(target, "__name__", spec.name)
        wrapper.__doc__ = target.__doc__
        wrapper.__wrapped__ = target
        wrapper.tool_spec = spec
        wrapper.tool_name = spec.name
        wrapper.tool_schema = spec.parameters
        wrapper.is_tool = True
        wrapper.to_openai_tool = spec.to_openai_tool
        wrapper.to_anthropic_tool = spec.to_anthropic_tool
        wrapper.to_mcp_tool = spec.to_mcp_tool
        wrapper.as_dict = spec.as_dict
        if register:
            target_registry[spec.name] = spec
        return wrapper

    if func is not None:
        if not callable(func):
            raise ToolSchemaError("@tool must decorate a callable")
        return decorate(func)
    return decorate


def collect_tools(namespace: Mapping[str, Any]) -> List[ToolSpec]:
    """Collect every ``@tool``-decorated callable in a module/namespace mapping."""
    specs: List[ToolSpec] = []
    seen = set()
    for value in namespace.values():
        spec = getattr(value, "tool_spec", None)
        if isinstance(spec, ToolSpec) and spec.name not in seen:
            seen.add(spec.name)
            specs.append(spec)
    return sorted(specs, key=lambda s: s.name)


def main() -> int:
    """Run the WHISP2-012 unittest suite and print the pass token on success."""
    import subprocess
    from pathlib import Path

    suite = Path(__file__).resolve().parents[2] / "tests" / "test_whisp2_012_tool_decorator.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-800:])
    if res.returncode != 0:
        print(res.stderr[-800:], file=sys.stderr)
        return 1
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
