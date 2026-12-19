"""OpenAI-compatible parallel function calling for the Pure-Silicon engine.

This module connects model-generated tool-call messages to an explicit local
allow-list. Calls execute concurrently, while their replies retain model call
order and carry the original IDs as OpenAI ``role=tool`` messages. It never
imports llama.cpp or evaluates model-provided code.
"""
from __future__ import annotations

import json
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

from atlas.api.tool_calls import parse_assistant_message


class ToolDispatchError(ValueError):
    """Invalid tool declaration, model call, or tool-handler configuration."""


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    name: str
    content: str
    error: bool = False

    def as_message(self) -> dict[str, str]:
        """Return an OpenAI-compatible tool reply message."""
        return {"role": "tool", "tool_call_id": self.call_id,
                "name": self.name, "content": self.content}


def _function_declaration(tool: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(tool, Mapping):
        raise ToolDispatchError("each tool declaration must be an object")
    if tool.get("type", "function") != "function":
        raise ToolDispatchError("only function tools are supported")
    function = tool.get("function", tool)
    if not isinstance(function, Mapping):
        raise ToolDispatchError("tool.function must be an object")
    name = function.get("name")
    if not isinstance(name, str) or not name or len(name) > 64:
        raise ToolDispatchError("function name must contain 1-64 characters")
    parameters = function.get("parameters", {"type": "object"})
    if not isinstance(parameters, Mapping) or parameters.get("type", "object") != "object":
        raise ToolDispatchError(f"tool {name!r} parameters must describe a JSON object")
    properties = parameters.get("properties", {})
    required = parameters.get("required", [])
    if not isinstance(properties, Mapping) or not isinstance(required, list):
        raise ToolDispatchError(f"tool {name!r} has invalid properties/required declarations")
    if any(not isinstance(key, str) for key in properties) or any(not isinstance(key, str) for key in required):
        raise ToolDispatchError(f"tool {name!r} property names must be strings")
    unknown_required = set(required) - set(properties)
    if unknown_required:
        raise ToolDispatchError(f"tool {name!r} requires undeclared parameters: {sorted(unknown_required)}")
    return function


def validate_tool_declarations(tools: Iterable[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    """Validate declarations and return the unique name-to-schema index."""
    declarations: dict[str, Mapping[str, Any]] = {}
    for tool in tools:
        function = _function_declaration(tool)
        name = str(function["name"])
        if name in declarations:
            raise ToolDispatchError(f"duplicate tool declaration {name!r}")
        declarations[name] = function
    return declarations


def validate_arguments(name: str, arguments: Mapping[str, Any],
                       declaration: Mapping[str, Any]) -> None:
    if not isinstance(arguments, Mapping):
        raise ToolDispatchError(f"arguments for {name!r} must be an object")
    parameters = declaration.get("parameters", {})
    properties = parameters.get("properties", {}) if isinstance(parameters, Mapping) else {}
    required = parameters.get("required", []) if isinstance(parameters, Mapping) else []
    missing = [key for key in required if key not in arguments]
    if missing:
        raise ToolDispatchError(f"tool {name!r} is missing required arguments: {missing}")
    if parameters.get("additionalProperties") is False:
        extra = set(arguments) - set(properties)
        if extra:
            raise ToolDispatchError(f"tool {name!r} received undeclared arguments: {sorted(extra)}")
    for key, value in arguments.items():
        schema = properties.get(key, {})
        kind = schema.get("type") if isinstance(schema, Mapping) else None
        valid = {
            "string": lambda x: isinstance(x, str),
            "boolean": lambda x: isinstance(x, bool),
            "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
            "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool),
            "object": lambda x: isinstance(x, Mapping),
            "array": lambda x: isinstance(x, list),
        }.get(kind)
        if valid and not valid(value):
            raise ToolDispatchError(f"argument {key!r} for {name!r} must be {kind}")


def _content(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ToolDispatchError(f"tool result is not JSON serializable: {exc}") from exc


def dispatch_tool_calls(message: str | Mapping[str, Any], *,
                        tools: Iterable[Mapping[str, Any]],
                        handlers: Mapping[str, Callable[..., Any]],
                        max_workers: int | None = None,
                        allow_json: bool = False,
                        raise_handler_errors: bool = False) -> list[ToolResult]:
    """Validate and concurrently invoke all model calls with deterministic reply order.

    ``message`` may be raw assistant text (including multiple ``<tool_call>``
    blocks) or a normalized OpenAI assistant message. Handler exceptions
    become explicit error results unless ``raise_handler_errors`` is enabled.
    The caller controls access by supplying only approved ``handlers``.
    """
    declarations = validate_tool_declarations(tools)
    if isinstance(message, str):
        parsed = parse_assistant_message(message, allow_json=allow_json)
    elif isinstance(message, Mapping):
        parsed = dict(message)
    else:
        raise TypeError("message must be assistant text or an object")
    calls = parsed.get("tool_calls", [])
    if not isinstance(calls, list):
        raise ToolDispatchError("assistant tool_calls must be a list")
    if not calls:
        return []
    if max_workers is not None and (isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1):
        raise ValueError("max_workers must be a positive integer or None")

    invocations: list[tuple[str, str, Mapping[str, Any], Callable[..., Any]]] = []
    seen_ids: set[str] = set()
    for call in calls:
        if not isinstance(call, Mapping) or call.get("type", "function") != "function":
            raise ToolDispatchError("each call must be a function tool call")
        call_id = call.get("id")
        function = call.get("function")
        if not isinstance(call_id, str) or not call_id or call_id in seen_ids:
            raise ToolDispatchError("tool call IDs must be non-empty and unique")
        seen_ids.add(call_id)
        if not isinstance(function, Mapping):
            raise ToolDispatchError(f"tool call {call_id!r} has no function object")
        name = function.get("name")
        declaration = declarations.get(name) if isinstance(name, str) else None
        handler = handlers.get(name) if isinstance(name, str) else None
        if declaration is None:
            raise ToolDispatchError(f"model requested undeclared tool {name!r}")
        if not callable(handler):
            raise ToolDispatchError(f"tool {name!r} has no approved handler")
        raw_args = function.get("arguments", "{}")
        try:
            arguments = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError as exc:
            raise ToolDispatchError(f"tool {name!r} arguments are invalid JSON: {exc.msg}") from exc
        if not isinstance(arguments, Mapping):
            raise ToolDispatchError(f"tool {name!r} arguments must decode to an object")
        validate_arguments(name, arguments, declaration)
        invocations.append((call_id, name, dict(arguments), handler))

    def invoke(item: tuple[str, str, Mapping[str, Any], Callable[..., Any]]) -> ToolResult:
        call_id, name, arguments, handler = item
        try:
            return ToolResult(call_id, name, _content(handler(**arguments)))
        except Exception as exc:
            if raise_handler_errors:
                raise
            return ToolResult(call_id, name, json.dumps({"error": str(exc)}, ensure_ascii=False), True)

    workers = max_workers or len(invocations)
    with ThreadPoolExecutor(max_workers=min(workers, len(invocations)),
                            thread_name_prefix="atlas-tool") as executor:
        futures: list[Future[ToolResult]] = [executor.submit(invoke, item) for item in invocations]
        return [future.result() for future in futures]


def dispatch_messages(message: str | Mapping[str, Any], **kwargs: Any) -> list[dict[str, str]]:
    """Return OpenAI ``role=tool`` messages for appending to a chat transcript."""
    return [result.as_message() for result in dispatch_tool_calls(message, **kwargs)]


def main() -> int:
    declarations = [
        {"type": "function", "function": {"name": "add", "parameters": {
            "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"], "additionalProperties": False}}},
        {"type": "function", "function": {"name": "label", "parameters": {
            "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}},
    ]
    text = ('<tool_call>{"name":"add","arguments":{"a":19,"b":23}}</tool_call>'
            '<tool_call>{"name":"label","arguments":{"text":"ready"}}</tool_call>')
    messages = dispatch_messages(text, tools=declarations,
                                 handlers={"add": lambda a, b: a + b,
                                           "label": lambda text: text.upper()})
    if len(messages) != 2 or json.loads(messages[0]["content"]) != 42 or messages[1]["content"] != "READY":
        raise RuntimeError("parallel tool-call smoke failed")
    print("SILICON-129 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
