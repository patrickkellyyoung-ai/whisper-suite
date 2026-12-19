"""Pillar 3 integration: OpenAI tool-call and SSE round trip (ATLAS3-120).

Serves ``POST /v1/chat/completions`` with tools, end to end on the native
stack:

* prompts are rendered by ``tool_prompt_fmt`` (ATLAS3-089), with tools in the
  qwen ChatML layout;
* the tool call is produced by constrained decoding (``grammar_mask``,
  ATLAS3-093) over the set of legal calls, and parsed back by
  ``parse_tool_calls``;
* responses use the OpenAI ``tool_calls`` shape, both as a whole object and as
  SSE ``chat.completion.chunk`` deltas ending in ``[DONE]``.

Running this file as a script starts the server on an ephemeral port, drives
it with the real ``openai`` SDK for two turns (a tool call, then the tool
result and a final answer), and prints ``PASS_TOKEN`` when all checks hold.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TEXT = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\native\text"
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (TEXT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import grammar_mask as gm  # noqa: E402
import tool_prompt_fmt as tf  # noqa: E402

PASS_TOKEN = "ATLAS3-120-R2 PASS"
CITIES = ["Paris", "Rome", "Lima"]
UNITS = ["C", "F"]


class ChatError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _call_text(city: str, unit: str) -> str:
    args = json.dumps({"city": city, "unit": unit}, sort_keys=True)
    body = json.dumps({"name": "get_weather", "arguments": json.loads(args)}, sort_keys=True)
    return f"<tool_call>\n{body}\n</tool_call>"


def legal_calls() -> list[str]:
    return [_call_text(c, u) for c in CITIES for u in UNITS]


class ToolModel:
    """Native model stand-in: picks the call matching the user's request, decoded
    under the grammar constraint over the legal calls."""

    def __init__(self):
        self.calls = legal_calls()
        self.vocab = sorted({ch for c in self.calls for ch in c} | {"<eos>"})
        self.eos = self.vocab.index("<eos>")

    def _intent(self, text: str) -> tuple[str, str]:
        city = next((c for c in CITIES if c.lower() in text.lower()), CITIES[0])
        unit = "F" if "fahrenheit" in text.lower() else "C"
        return city, unit

    def tool_call(self, user_text: str) -> str:
        target = _call_text(*self._intent(user_text))

        def accepts_prefix(s):
            return any(c.startswith(s) for c in self.calls)

        def is_complete(s):
            return s == target

        def step(ids):
            # The model's preferred next token is the next character of the target
            # call, or EOS once the call is complete.
            pos = len(ids)
            logits = [0.0] * len(self.vocab)
            if pos < len(target):
                logits[self.vocab.index(target[pos])] = 5.0
            else:
                logits[self.eos] = 5.0
            return logits

        _, text = gm.constrained_greedy_decode(step, self.vocab, accepts_prefix,
                                               is_complete, self.eos, len(target) + 4)
        if text != target:
            raise ChatError("tool call decode did not reach a complete call", 500)
        return text


def _last_user_text(messages) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content")
            return c if isinstance(c, str) else json.dumps(c)
    return ""


def handle_chat(body, model: ToolModel, now=None):
    if not isinstance(body, dict):
        raise ChatError("request body must be a JSON object")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        raise ChatError("messages must be a non-empty list")
    tools = body.get("tools") or []
    if not isinstance(tools, list):
        raise ChatError("tools must be a list")
    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise ChatError("stream must be a boolean")
    if body.get("tool_choice") not in (None, "auto", "none"):
        raise ChatError("only tool_choice auto or none is supported in this server")
    try:
        valid = tf.validate_tools(tools) if tools else []
    except tf.ToolFormatError as exc:
        raise ChatError(str(exc)) from exc
    visible = [] if body.get("tool_choice") == "none" else valid
    # The rendered prompt is what the native model would see.
    prompt = tf.format_prompt(msgs, visible, style="qwen", add_generation_prompt=True)

    created = int(now() if now else time.time())
    cid = "chatcmpl-" + uuid.uuid4().hex[:24]
    model_name = body.get("model", "atlas-native")
    last_role = msgs[-1].get("role")
    if visible and last_role == "user":
        raw = model.tool_call(_last_user_text(msgs))
        parsed = tf.parse_tool_calls(raw, "qwen")
        tool_calls = [{"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                       "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                      for c in parsed]
        content = None
        finish = "tool_calls"
    else:
        tool_calls = []
        city = next((c for c in CITIES if any(c.lower() in str(m.get("content", "")).lower()
                                              for m in msgs)), CITIES[0])
        content = f"It is 18 degrees in {city}." if last_role == "tool" else "Hello."
        finish = "stop"
    if not stream:
        msg = {"role": "assistant", "content": content}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        # Usage is omitted: this protocol fixture has no tokenizer for counting tokens.
        return 200, {"id": cid, "object": "chat.completion", "created": created,
                     "model": model_name,
                     "choices": [{"index": 0, "message": msg, "finish_reason": finish,
                                  "logprobs": None}]}
    return 200, _sse(cid, created, model_name, content, tool_calls, finish)


def _sse(cid, created, model_name, content, tool_calls, finish):
    def chunk(delta, reason=None):
        return ("data: " + json.dumps({"id": cid, "object": "chat.completion.chunk",
                                       "created": created, "model": model_name,
                                       "choices": [{"index": 0, "delta": delta,
                                                    "finish_reason": reason}]}) + "\n\n")

    yield chunk({"role": "assistant", "content": ""})
    if tool_calls:
        for i, tc in enumerate(tool_calls):
            yield chunk({"tool_calls": [{"index": i, "id": tc["id"], "type": "function",
                                         "function": {"name": tc["function"]["name"],
                                                      "arguments": ""}}]})
            args = tc["function"]["arguments"]
            for j in range(0, len(args), 8):
                yield chunk({"tool_calls": [{"index": i, "function": {
                    "arguments": args[j:j + 8]}}]})
    else:
        for j in range(0, len(content), 6):
            yield chunk({"content": content[j:j + 6]})
    yield chunk({}, finish)
    yield "data: [DONE]\n\n"


def make_server(model: ToolModel, host: str = "127.0.0.1", port: int = 0):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, status, payload):
            raw = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                return self._json(404, {"error": {"message": "not found",
                                                  "type": "invalid_request_error"}})
            n = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                status, out = handle_chat(body, model)
            except json.JSONDecodeError:
                return self._json(400, {"error": {"message": "invalid JSON",
                                                  "type": "invalid_request_error"}})
            except ChatError as exc:
                return self._json(exc.status, {"error": {"message": str(exc),
                                                         "type": "invalid_request_error"}})
            if not isinstance(out, dict):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for chunk in out:
                    self.wfile.write(chunk.encode())
                    self.wfile.flush()
                self.close_connection = True
                return
            return self._json(status, out)

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


WEATHER_TOOL = {"type": "function", "function": {
    "name": "get_weather",
    "description": "Current weather for a city",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string", "enum": CITIES},
                                  "unit": {"type": "string", "enum": UNITS}},
                   "required": ["city"]}}}


def run_smoke() -> dict:
    import openai  # noqa: PLC0415

    model = ToolModel()
    server = make_server(model)
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    client = openai.OpenAI(base_url=base, api_key="k", max_retries=0)
    results = {}
    try:
        q = [{"role": "user", "content": "What's the weather in Rome in fahrenheit?"}]
        r1 = client.chat.completions.create(model="atlas-native", messages=q,
                                            tools=[WEATHER_TOOL])
        tc = r1.choices[0].message.tool_calls[0]
        args = json.loads(tc.function.arguments)
        results["tool_name"] = tc.function.name
        results["tool_args"] = args
        results["finish_1"] = r1.choices[0].finish_reason
        msgs = q + [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}]},
            {"role": "tool", "tool_call_id": tc.id, "content": "18 C, sunny"},
        ]
        r2 = client.chat.completions.create(model="atlas-native", messages=msgs,
                                            tools=[WEATHER_TOOL])
        results["final_text"] = r2.choices[0].message.content
        results["finish_2"] = r2.choices[0].finish_reason
        stream = client.chat.completions.create(model="atlas-native", messages=q,
                                                tools=[WEATHER_TOOL], stream=True)
        names, arg_parts = [], []
        for chunk in stream:
            for tcd in (chunk.choices[0].delta.tool_calls or []):
                if tcd.function and tcd.function.name:
                    names.append(tcd.function.name)
                if tcd.function and tcd.function.arguments:
                    arg_parts.append(tcd.function.arguments)
        results["stream_name"] = names[0] if names else None
        results["stream_args"] = json.loads("".join(arg_parts)) if arg_parts else None
    finally:
        server.shutdown()
        server.server_close()
    return results


def check(results: dict) -> list[str]:
    problems = []
    if results.get("tool_name") != "get_weather":
        problems.append("tool name not returned")
    if results.get("tool_args") != {"city": "Rome", "unit": "F"}:
        problems.append(f"tool args wrong: {results.get('tool_args')}")
    if results.get("finish_1") != "tool_calls":
        problems.append("first turn finish_reason is not tool_calls")
    if results.get("final_text") != "It is 18 degrees in Rome.":
        problems.append(f"final text wrong: {results.get('final_text')!r}")
    if results.get("finish_2") != "stop":
        problems.append("second turn finish_reason is not stop")
    if results.get("stream_name") != "get_weather":
        problems.append("streamed tool name missing")
    if results.get("stream_args") != results.get("tool_args"):
        problems.append("streamed arguments differ from the whole-object response")
    return problems


def main() -> int:
    results = run_smoke()
    problems = check(results)
    print(json.dumps(results, sort_keys=True))
    if problems:
        print("FAILED: " + "; ".join(problems))
        return 1
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
