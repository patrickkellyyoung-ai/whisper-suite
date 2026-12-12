"""APEX-017: stream chat completions against a local llama-server stand-in."""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ChatMessage  # noqa: E402
from apex.providers.llamacpp_adapter import LlamaCppAdapter  # noqa: E402

TOKEN = "APEX_017_OK"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send(200, b'{"status":"ok"}', "application/json")
        elif self.path == "/v1/models":
            body = json.dumps({"object": "list", "data": [{"id": "tiny-llama", "object": "model"}]}).encode()
            self._send(200, body, "application/json")
        elif self.path == "/props":
            body = json.dumps({"default_generation_settings": {"n_ctx": 2048}}).encode()
            self._send(200, body, "application/json")
        else:
            self._send(404, b"{}", "application/json")

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        assert payload["model"] == "tiny-llama"
        assert payload["stream"] is True
        assert payload["messages"][0]["content"] == "hi"
        chunks = [
            b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n',
            b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n',
            b"data: [DONE]\n\n",
        ]
        body = b"".join(chunks)
        self._send(200, body, "text/event-stream")


def test_streaming_inference_against_local_server() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        adapter = LlamaCppAdapter(base, timeout_s=5)
        assert adapter.health()["status"] == "ok"
        models = adapter.list_models()
        assert models[0]["id"] == "tiny-llama"
        caps = adapter.capabilities("tiny-llama")
        assert caps.context_length == 2048
        assert caps.supports_streaming is True
        pieces = list(adapter.stream("tiny-llama", [ChatMessage(role="user", content="hi")]))
        assert pieces == ["Hel", "lo"]
        done = adapter.generate("tiny-llama", [ChatMessage(role="user", content="hi")])
        assert done.content == "Hello"
        assert done.provider == "llamacpp"
        assert done.model == "tiny-llama"
    finally:
        server.shutdown()
        server.server_close()


def main() -> int:
    import pytest
    rc = pytest.main([__file__, "-q"])
    if rc != 0:
        print("FAIL llamacpp")
        return int(rc) or 1
    print("PASS stream=1")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
