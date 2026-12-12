"""APEX-011: exercise the adapter against an actual local HTTP test server."""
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
from apex.providers.atlas_adapter import AtlasAdapter  # noqa: E402
from apex.providers.base import ProviderError  # noqa: E402


class AtlasContractHandler(BaseHTTPRequestHandler):
    calls: list[tuple[str, dict | None, str | None]] = []

    def log_message(self, _format, *_args):
        pass

    def _send(self, status: int, payload: dict):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):  # noqa: N802
        self.calls.append(("GET", None, self.path))
        if self.path == "/v1/models":
            return self._send(200, {"object": "list", "data": [
                {"id": "golden-small", "object": "model", "owned_by": "atlas"}]})
        if self.path == "/v1/atlas/hardware":
            return self._send(200, {"devices": [{"name": "test-device", "free_vram_mb": 512}]})
        if self.path == "/v1/atlas/models/golden-small/inspect":
            return self._send(200, {"alias": "golden-small", "inspect": {"format": "gguf"}})
        return self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        size = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(size) or b"{}")
        self.calls.append(("POST", payload, self.path))
        if self.path == "/v1/chat/completions":
            if payload.get("model") != "golden-small" or not payload.get("messages"):
                return self._send(400, {"error": "invalid chat request"})
            return self._send(200, {
                "id": "chatcmpl-test", "object": "chat.completion", "model": "golden-small",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello from ATLAS"},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 3},
            })
        if self.path == "/v1/atlas/models/golden-small/load":
            return self._send(200, {"loaded": "golden-small", "device": payload.get("device", "cpu")})
        return self._send(404, {"error": "not found"})


@pytest.fixture
def atlas_server():
    AtlasContractHandler.calls = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), AtlasContractHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_models_chat_and_atlas_routes_follow_contract(atlas_server):
    adapter = AtlasAdapter(atlas_server, api_key="unit-key", timeout_s=2)
    models = adapter.list_models()
    assert models == [{"id": "golden-small", "object": "model", "owned_by": "atlas",
                       "provider": "atlas"}]
    assert adapter.capabilities("golden-small").is_local

    answer = adapter.generate("golden-small", [ChatMessage(role="user", content="ping")],
                              temperature=0, max_tokens=12)
    assert answer.content == "hello from ATLAS"
    assert answer.prompt_tokens == 4
    assert answer.provider == "atlas"
    assert list(adapter.stream("golden-small", [ChatMessage(role="user", content="ping")])) == [
        "hello from ATLAS"]

    assert adapter.atlas_get("hardware")["devices"][0]["name"] == "test-device"
    assert adapter.inspect_model("golden-small")["inspect"]["format"] == "gguf"
    assert adapter.load_model("golden-small", device="cpu")["loaded"] == "golden-small"

    calls = AtlasContractHandler.calls
    assert any(method == "GET" and path == "/v1/models" for method, _, path in calls)
    chat = next(payload for method, payload, path in calls
                if method == "POST" and path == "/v1/chat/completions")
    assert chat["messages"] == [{"role": "user", "content": "ping"}]


def test_missing_model_is_reported(atlas_server):
    adapter = AtlasAdapter(atlas_server)
    with pytest.raises(ProviderError) as exc:
        adapter.capabilities("not-registered")
    assert exc.value.code == "MODEL_NOT_FOUND"


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("APEX-011_ATLAS_ADAPTER_OK")
    raise SystemExit(rc)
