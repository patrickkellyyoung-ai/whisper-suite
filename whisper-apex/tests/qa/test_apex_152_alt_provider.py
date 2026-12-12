"""APEX-152: Ollama / llama.cpp provider-swap test.

Boots a local HTTP server mimicking Ollama's /api/tags and llama.cpp's
/health, /v1/models, /v1/chat/completions, then swaps the runtime between
the two providers and verifies the same prompt produces responses from
each provider.
"""
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ChatMessage  # noqa: E402
from apex.providers.llamacpp_adapter import LlamaCppAdapter  # noqa: E402
from apex.providers.ollama_adapter import OllamaAdapter  # noqa: E402


class _OllamaHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path == "/api/tags":
            body = json.dumps({"models": [{"name": "ollama-model:latest"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        body = json.dumps({"message": {"role": "assistant", "content": "ollama reply"}, "done": True}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _LlamaHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send({"status": "ok"})
        elif self.path == "/v1/models":
            self._send({"data": [{"id": "llamacpp-model:latest"}]})
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        # llama.cpp streams OpenAI-style SSE
        payload = json.dumps({"choices": [{"delta": {"content": "llamacpp reply"}}]})
        body = f"data: {payload}\n\ndata: [DONE]\n\n".encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture()
def servers():
    ollama = ThreadingHTTPServer(("127.0.0.1", 0), _OllamaHandler)
    llama = ThreadingHTTPServer(("127.0.0.1", 0), _LlamaHandler)
    t1 = threading.Thread(target=ollama.serve_forever, daemon=True)
    t2 = threading.Thread(target=llama.serve_forever, daemon=True)
    t1.start()
    t2.start()
    yield f"http://127.0.0.1:{ollama.server_port}", f"http://127.0.0.1:{llama.server_port}"
    ollama.shutdown()
    llama.shutdown()
    ollama.server_close()
    llama.server_close()


def test_provider_swap_between_ollama_and_llamacpp(servers):
    ollama_url, llamacpp_url = servers
    ollama = OllamaAdapter(base_url=ollama_url, name="ollama")
    llamacpp = LlamaCppAdapter(base_url=llamacpp_url, name="llamacpp")

    # Both list their models
    ollama_models = ollama.list_models()
    assert any(m["name"] == "ollama-model:latest" for m in ollama_models)
    llama_models = llamacpp.list_models()
    assert any(m["id"] == "llamacpp-model:latest" for m in llama_models)

    # Ollama generate
    msgs = [ChatMessage(role="user", content="hello")]
    resp = ollama.generate("ollama-model:latest", msgs)
    assert "ollama reply" in resp.content

    # LlamaCpp generate (streams then joins)
    resp2 = llamacpp.generate("llamacpp-model:latest", msgs)
    assert "llamacpp reply" in resp2.content

    # Streaming from Ollama
    chunks = list(ollama.stream("ollama-model:latest", msgs))
    assert any("ollama reply" in c for c in chunks)

    # Streaming from LlamaCpp
    chunks2 = list(llamacpp.stream("llamacpp-model:latest", msgs))
    assert any("llamacpp reply" in c for c in chunks2)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("APEX-152 PASS: Ollama / llama.cpp provider-swap verified")
    raise SystemExit(rc)
