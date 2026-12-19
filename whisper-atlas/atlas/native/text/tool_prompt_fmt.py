"""OpenAI `tools` / `tool_choice` prompt formatter and tool-call parser (ATLAS3-089).

Three prompt styles are supported:

* ``qwen``   ChatML. Tool schemas sit in a <tools> block in the system turn.
             The model answers with <tool_call>{"name","arguments"}</tool_call>.
* ``hermes`` The same wire format as qwen with the Hermes system preamble.
* ``llama``  Llama 3.1 header tokens. Schemas are given as JSON in the system
             turn. The model answers with {"name","parameters"} JSON.

``tool_choice`` follows the OpenAI meaning:

* ``"auto"`` (default) the model may call a tool or answer directly.
* ``"none"`` tools are not shown and no tool block is emitted.
* ``"required"`` the model must call one of the tools.
* ``{"type":"function","function":{"name":N}}`` the model must call tool N,
  and only tool N is shown.

``parse_tool_calls`` reads model output in the matching style and returns
``[{"name": str, "arguments": dict}, ...]``.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

STYLES = ("qwen", "hermes", "llama")
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class ToolFormatError(ValueError):
    """Raised for invalid tools, unknown styles or malformed tool calls."""


def validate_tools(tools: Sequence[Mapping[str, Any]]) -> list[dict]:
    out = []
    seen = set()
    for t in tools:
        if t.get("type") != "function" or not isinstance(t.get("function"), Mapping):
            raise ToolFormatError("each tool must be {'type':'function','function':{...}}")
        fn = dict(t["function"])
        name = fn.get("name")
        if not isinstance(name, str) or not _NAME_RE.match(name):
            raise ToolFormatError(f"invalid tool name {name!r}")
        if name in seen:
            raise ToolFormatError(f"duplicate tool name {name!r}")
        seen.add(name)
        params = fn.get("parameters", {"type": "object", "properties": {}})
        if not isinstance(params, Mapping):
            raise ToolFormatError("parameters must be a JSON-schema object")
        fn["parameters"] = dict(params)
        out.append({"type": "function", "function": fn})
    return out


def resolve_choice(tools: list[dict], tool_choice: Any) -> tuple[list[dict], str]:
    """Return (visible tools, mode) where mode is auto | none | required."""
    if tool_choice is None or tool_choice == "auto":
        return tools, "auto"
    if tool_choice == "none":
        return [], "none"
    if tool_choice == "required":
        if not tools:
            raise ToolFormatError("tool_choice 'required' needs at least one tool")
        return tools, "required"
    if isinstance(tool_choice, Mapping):
        if tool_choice.get("type") != "function":
            raise ToolFormatError("object tool_choice must have type 'function'")
        name = (tool_choice.get("function") or {}).get("name")
        match = [t for t in tools if t["function"]["name"] == name]
        if not match:
            raise ToolFormatError(f"tool_choice names unknown tool {name!r}")
        return match, "required"
    raise ToolFormatError(f"unsupported tool_choice {tool_choice!r}")


def _schema_lines(tools: list[dict]) -> str:
    return "\n".join(json.dumps(t, sort_keys=True) for t in tools)


def _system_text(style: str, tools: list[dict], mode: str, base: str) -> str:
    if not tools:
        return base
    if style == "llama":
        body = (base + "\n\nYou have access to the following functions. "
                "To call one, reply only with JSON of the form "
                '{"name": <function>, "parameters": {...}}.\n' + _schema_lines(tools))
    else:
        body = (base + "\n\nYou are provided with function signatures within <tools></tools> "
                "XML tags:\n<tools>\n" + _schema_lines(tools) + "\n</tools>\n\n"
                "For each function call, return a json object with function name and "
                "arguments within <tool_call></tool_call> XML tags:\n"
                "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
                "</tool_call>")
    if mode == "required":
        body += "\nYou must call one of the functions above in your reply."
    return body


def format_prompt(messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] = (),
                  tool_choice: Any = None, style: str = "qwen",
                  add_generation_prompt: bool = True) -> str:
    if style not in STYLES:
        raise ToolFormatError(f"unknown style {style!r}")
    valid = validate_tools(tools) if tools else []
    visible, mode = resolve_choice(valid, tool_choice)
    system = ""
    body_msgs = list(messages)
    if body_msgs and body_msgs[0].get("role") == "system":
        system = str(body_msgs[0].get("content", ""))
        body_msgs = body_msgs[1:]
    base = {"qwen": "You are a helpful assistant.",
            "hermes": "You are a function calling AI model.",
            "llama": "You are a helpful assistant."}[style]
    if style == "llama":
        return _format_llama(system, base, visible, mode, body_msgs, add_generation_prompt)
    return _format_chatml(system, base, visible, mode, body_msgs, style, add_generation_prompt)


def _format_chatml(system, base, tools, mode, msgs, style, gen):
    parts = []
    sys_text = _system_text(style, tools, mode, system or base)
    parts.append(f"<|im_start|>system\n{sys_text}<|im_end|>\n")
    for m in msgs:
        role = m.get("role")
        content = m.get("content", "")
        if role == "tool":
            parts.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n")
        elif role == "assistant" and m.get("tool_calls"):
            calls = "".join(
                "\n<tool_call>\n" + json.dumps({"name": c["function"]["name"],
                                               "arguments": _as_obj(c["function"].get("arguments"))},
                                              sort_keys=True) + "\n</tool_call>"
                for c in m["tool_calls"])
            parts.append(f"<|im_start|>assistant\n{content}{calls}<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if gen:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _format_llama(system, base, tools, mode, msgs, gen):
    parts = ["<|begin_of_text|>"]
    sys_text = _system_text("llama", tools, mode, system or base)
    parts.append(f"<|start_header_id|>system<|end_header_id|>\n\n{sys_text}<|eot_id|>")
    for m in msgs:
        role = m.get("role")
        content = m.get("content", "")
        if role == "tool":
            parts.append(f"<|start_header_id|>ipython<|end_header_id|>\n\n{content}<|eot_id|>")
        elif role == "assistant" and m.get("tool_calls"):
            calls = "\n".join(json.dumps({"name": c["function"]["name"],
                                          "parameters": _as_obj(c["function"].get("arguments"))},
                                         sort_keys=True) for c in m["tool_calls"])
            parts.append(f"<|start_header_id|>assistant<|end_header_id|>\n\n{calls}<|eot_id|>")
        else:
            parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>")
    if gen:
        parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    return "".join(parts)


def _as_obj(args):
    if args is None:
        return {}
    if isinstance(args, str):
        try:
            return json.loads(args)
        except json.JSONDecodeError as exc:
            raise ToolFormatError("tool call arguments are not valid JSON") from exc
    if isinstance(args, Mapping):
        return dict(args)
    raise ToolFormatError("tool call arguments must be an object or JSON string")


_QWEN_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def parse_tool_calls(output: str, style: str = "qwen") -> list[dict]:
    if style not in STYLES:
        raise ToolFormatError(f"unknown style {style!r}")
    if style == "llama":
        calls = []
        for line in output.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            calls.append(_one_call(line, key="parameters"))
        return calls
    return [_one_call(m, key="arguments") for m in _QWEN_RE.findall(output)]


def _one_call(raw: str, key: str) -> dict:
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ToolFormatError(f"tool call is not valid JSON: {raw[:60]!r}") from exc
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        raise ToolFormatError("tool call needs a string 'name'")
    args = obj.get(key, obj.get("arguments", obj.get("parameters", {})))
    if not isinstance(args, dict):
        raise ToolFormatError("tool call arguments must be an object")
    return {"name": obj["name"], "arguments": args}
