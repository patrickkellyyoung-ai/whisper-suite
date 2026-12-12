"""Normalize Qwen tool blocks and JSON function calls to the OpenAI contract.

Only explicit <tool_call> blocks are interpreted inside prose. Bare JSON is
interpreted only when the caller opts in (for a request advertising tools).
Malformed explicit calls raise ValueError; they are never executed or repaired.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any

_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
_OPEN = "<tool_call>"
_CLOSE = "</tool_call>"


def _json(text: str) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant: {value}")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_object)


def _normalize(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, dict) and "tool_calls" in value:
        value = value["tool_calls"]
    entries = value if isinstance(value, list) else [value]
    if not entries:
        raise ValueError("tool-call block must contain at least one call")
    calls: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each tool call must be a JSON object")
        if entry.get("type", "function") != "function":
            raise ValueError("only function tool calls are supported")
        function = entry.get("function", entry)
        if not isinstance(function, dict):
            raise ValueError("function must be a JSON object")
        name = function.get("name")
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError("function name must be 1-64 letters, digits, underscores or hyphens")
        if "arguments" not in function and "parameters" not in function:
            raise ValueError(f"missing arguments for function {name}")
        arguments = function.get("arguments", function.get("parameters"))
        if isinstance(arguments, str):
            arguments = _json(arguments)
        if not isinstance(arguments, dict):
            raise ValueError(f"arguments for function {name} must be a JSON object")
        call_id = entry.get("id")
        if call_id is not None and (not isinstance(call_id, str) or not call_id.strip()):
            raise ValueError("tool call id must be a non-empty string")
        calls.append({
            "id": call_id if call_id is not None else f"call_{uuid.uuid4().hex}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(arguments, ensure_ascii=False, allow_nan=False,
                                        separators=(",", ":")),
            },
        })
    return calls


def parse_assistant_message(text: str, *, allow_json: bool = False) -> dict[str, Any]:
    """Return assistant content plus optional SDK/WhisperCLI-compatible calls."""
    if not isinstance(text, str):
        raise TypeError("assistant text must be a string")
    calls: list[dict[str, Any]] = []
    content: list[str] = []
    cursor = 0
    while True:
        start = text.find(_OPEN, cursor)
        if start < 0:
            remainder = text[cursor:]
            if _CLOSE in remainder:
                raise ValueError("unmatched closing tool-call tag")
            content.append(remainder)
            break
        prefix = text[cursor:start]
        if _CLOSE in prefix:
            raise ValueError("unmatched closing tool-call tag")
        content.append(prefix)
        # Decode first so literal closing tags inside JSON strings are safe.
        body = text[start + len(_OPEN):]
        stripped = body.lstrip()
        decoder = json.JSONDecoder()
        try:
            _, end = decoder.raw_decode(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid tool-call JSON: {exc.msg}") from exc
        payload = stripped[:end]
        suffix = stripped[end:].lstrip()
        if not suffix.startswith(_CLOSE):
            raise ValueError("tool-call JSON must be followed by </tool_call>")
        calls.extend(_normalize(_json(payload)))
        cursor = len(text) - len(suffix) + len(_CLOSE)
    if not calls and allow_json and text.strip().startswith(("{", "[")):
        value = _json(text)
        explicit = isinstance(value, dict) and (
            "tool_calls" in value or "function" in value or
            ("name" in value and ("arguments" in value or "parameters" in value))
        )
        if isinstance(value, list):
            explicit = bool(value) and all(
                isinstance(entry, dict) and ("name" in entry or "function" in entry)
                for entry in value
            )
        if explicit:
            calls = _normalize(value)
            content = []
    if len({call["id"] for call in calls}) != len(calls):
        raise ValueError("duplicate tool call ids")
    message: dict[str, Any] = {"role": "assistant", "content": text}
    if calls:
        message["content"] = "".join(content).strip() or None
        message["tool_calls"] = calls
    return message


def parse_tool_calls(text: str, *, allow_json: bool = False) -> list[dict[str, Any]]:
    return parse_assistant_message(text, allow_json=allow_json).get("tool_calls", [])


def main() -> None:
    import sys
    import unittest
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    suite = unittest.defaultTestLoader.discover(
        str(root / "tests"), pattern="test_tool_calls.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("ATLAS237_TOOL_CALLS_OK")


if __name__ == "__main__":
    main()
