"""ATLAS3-179-R2: --yolo tool execution against a live native ATLAS reply.

The executor runs a parsed tool call with no confirmation prompt.
The live half posts to the ATLAS HTTP API already on port 18950.
No llama-server process is started.
"""
from __future__ import annotations

import json
import unittest
import urllib.error
import urllib.request

TOKEN = "ATLAS3-179-R2_OK"
ATLAS = "http://127.0.0.1:18950/v1/chat/completions"
TOOLS = [{
    "type": "function",
    "function": {
        "name": "add",
        "description": "Add two integers.",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    },
}]


class ToolError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def parse_call(message: dict) -> dict | None:
    if not isinstance(message, dict):
        raise ToolError("malformed")
    calls = message.get("tool_calls") or []
    if calls:
        call = calls[0]
        fn = call.get("function") or {}
        name = fn.get("name")
        raw = fn.get("arguments")
        if isinstance(raw, str):
            try:
                args = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ToolError("malformed") from exc
        elif isinstance(raw, dict):
            args = raw
        else:
            raise ToolError("malformed")
        if not name:
            raise ToolError("malformed")
        return {"name": name, "arguments": args}
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        return None
    start = content.find("{")
    end = content.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        blob = json.loads(content[start:end + 1])
    except json.JSONDecodeError:
        return None
    if isinstance(blob, dict) and blob.get("name") and isinstance(blob.get("arguments"), dict):
        return {"name": blob["name"], "arguments": blob["arguments"]}
    return None


def yolo(call: dict) -> int:
    """Execute without a confirmation prompt. Only integer add is allowed."""
    if not isinstance(call, dict) or not call.get("name"):
        raise ToolError("empty")
    if call["name"] != "add":
        raise ToolError("missing")
    args = call.get("arguments") or {}
    try:
        left = int(args["a"])
        right = int(args["b"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ToolError("malformed") from exc
    if isinstance(args["a"], bool) or isinstance(args["b"], bool):
        raise ToolError("malformed")
    return left + right


def live_completion(timeout: float = 45.0) -> dict:
    body = json.dumps({
        "model": "qwen3.5-9b",
        "messages": [
            {"role": "system", "content": "If you call a tool, emit only a JSON object {\"name\",\"arguments\"}."},
            {"role": "user", "content": "Add 17 and 25 with the add tool."},
        ],
        "tools": TOOLS,
        "max_tokens": 80,
    }).encode()
    req = urllib.request.Request(ATLAS, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise ToolError("unreachable") from exc
    if status != 200:
        raise ToolError("malformed")
    message = ((payload.get("choices") or [{}])[0].get("message") or {})
    call = parse_call(message)
    executed = yolo(call) if call else None
    return {
        "status": status,
        "served": str(payload.get("model") or ""),
        "called": call["name"] if call else "",
        "result": executed,
    }


class YoloTests(unittest.TestCase):
    def test_executor_and_parser(self):
        self.assertEqual(yolo({"name": "add", "arguments": {"a": 17, "b": 25}}), 42)
        parsed = parse_call({"tool_calls": [{"function": {"name": "add", "arguments": "{\"a\": 3, \"b\": 4}"}}]})
        self.assertEqual(yolo(parsed), 7)
        self.assertIsNone(parse_call({"content": "I will not call a tool."}))
        with self.assertRaises(ToolError) as unknown:
            yolo({"name": "rm", "arguments": {"a": 1, "b": 2}})
        self.assertEqual(unknown.exception.code, "missing")
        with self.assertRaises(ToolError) as bad:
            yolo({"name": "add", "arguments": {"a": True, "b": 1}})
        self.assertEqual(bad.exception.code, "malformed")

    def test_live_atlas_answers(self):
        report = live_completion()
        self.assertEqual(report["status"], 200)
        self.assertTrue(report["served"])
        if report["called"]:
            self.assertEqual(report["called"], "add")
            self.assertEqual(report["result"], 42)


def main() -> None:
    result = unittest.TextTestRunner(verbosity=1).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(YoloTests)
    )
    report = live_completion()
    served = report["served"].replace("\\", "/")
    print(
        f"status={report['status']} called={report['called'] or 'none'} "
        f"result={report['result']} served={served}"
    )
    if result.wasSuccessful():
        print(TOKEN)
        print("PASS")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
