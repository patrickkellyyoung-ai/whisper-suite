"""APEX-016: Ollama tags, chat, generate, NDJSON, and tool-call contracts."""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ChatMessage  # noqa: E402
from apex.providers.base import ProviderError  # noqa: E402
from apex.providers.ollama_adapter import OllamaAdapter  # noqa: E402


class OllamaHandler(BaseHTTPRequestHandler):
    requests: list[tuple[str, dict | None]] = []

    def log_message(self, _format, *_args):
        pass

    def _send(self, body: dict):
        raw = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):  # noqa: N802
        self.requests.append((self.path, None))
        if self.path == "/api/tags":
            return self._send({"models": [{"name": "llama3:latest", "size": 1234,
                                            "details": {"family": "llama"}}]})
        return self._send({"error": "unknown route"})

    def do_POST(self):  # noqa: N802
        size = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(size) or b"{}")
        self.requests.append((self.path, payload))
        if self.path == "/api/chat" and payload.get("stream") is True:
            frames = [
                {"model": payload["model"], "message": {"role": "assistant", "content": "hi "}, "done": False},
                {"model": payload["model"], "message": {"role": "assistant", "content": "there"}, "done": False},
                {"model": payload["model"], "message": {"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": "read", "arguments": {"path": "note.txt"}}}]}, "done": True,
                 "done_reason": "stop", "prompt_eval_count": 5, "eval_count": 2},
            ]
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.end_headers()
            for frame in frames:
                self.wfile.write(json.dumps(frame).encode() + b"\n")
                self.wfile.flush()
            return
        if self.path == "/api/chat":
            return self._send({"model": payload["model"], "message": {
                "role": "assistant", "content": "done", "tool_calls": [
                    {"id": "call-7", "function": {"name": "read", "arguments": {"path": "note.txt"}}}]},
                "done": True, "done_reason": "stop", "prompt_eval_count": 5, "eval_count": 1})
        if self.path == "/api/generate":
            return self._send({"model": payload["model"], "response": "generated",
                               "done": True, "prompt_eval_count": 3, "eval_count": 1})
        return self._send({"error": "unknown route"})


@pytest.fixture
def ollama_server():
    OllamaHandler.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), OllamaHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_chat_tools_models_and_text_generation(ollama_server):
    adapter = OllamaAdapter(ollama_server, timeout_s=2)
    models = adapter.list_models()
    assert models[0]["name"] == "llama3:latest"
    assert adapter.capabilities("llama3:latest").supports_tools

    answer = adapter.generate("llama3:latest", [ChatMessage("user", "hello")],
                              tools=[{"type": "function", "function": {"name": "read"}}],
                              temperature=0, max_tokens=20)
    assert answer.content == "done"
    assert answer.tool_calls[0].name == "read"
    assert answer.tool_calls[0].arguments == {"path": "note.txt"}
    assert answer.prompt_tokens == 5

    generated = adapter.generate_text("llama3:latest", "hello", system="be brief")
    assert generated.content == "generated"
    assert generated.completion_tokens == 1
    requests = OllamaHandler.requests
    chat = next(payload for path, payload in requests if path == "/api/chat")
    assert chat["messages"] == [{"role": "user", "content": "hello"}]
    assert chat["tools"] and chat["options"]["num_predict"] == 20
    assert any(path == "/api/generate" and payload["system"] == "be brief"
               for path, payload in requests)


def test_ndjson_stream_preserves_text_tool_calls_and_final_stats(ollama_server):
    adapter = OllamaAdapter(ollama_server, timeout_s=2)
    events = list(adapter.stream_events("llama3:latest", [ChatMessage("user", "hello")]))
    assert [event["content"] for event in events] == ["hi ", "there", ""]
    assert events[-1]["done"] is True
    assert events[-1]["tool_calls"][0]["function"]["name"] == "read"
    assert events[-1]["prompt_tokens"] == 5
    assert list(adapter.stream("llama3:latest", [ChatMessage("user", "hello")])) == ["hi ", "there"]


def test_uninstalled_model_is_reported(ollama_server):
    with pytest.raises(ProviderError) as exc:
        OllamaAdapter(ollama_server).capabilities("missing")
    assert exc.value.code == "MODEL_NOT_FOUND"


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("APEX-016_OLLAMA_CONTRACT_OK")
    raise SystemExit(rc)
