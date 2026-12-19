"""Real loopback ATLAS protocol tests with the functional offline MockProvider.

No model files or shared live residency are changed. Optional catalogue checks
require WHISPER_ATLAS_LIVE_URL; generation additionally requires
WHISPER_ATLAS_LIVE_MODEL. URLs must be local. Skips are not live-model evidence.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError

import pytest
from whisper_lang.ai.ask_runtime import AskRuntime
from whisper_lang.ai.config import AIConfig
from whisper_lang.ai.mock_provider import MockProvider
from whisper_lang.ai.provider_router import ProviderRouter
from whisper_lang.stdlib.atlas_client import AtlasClient
from whisper_lang.stdlib.atlas_v2 import Atlas, AtlasError

MODEL_BYTES = 4096  # Synthetic catalogue metadata, not real GPU/model residency.


@pytest.fixture
def atlas_protocol():
    provider = MockProvider(seed="whisp374")
    requests, resident = [], set()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            return

        def respond(self, value, status=200):
            body = json.dumps(value).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/models":
                self.respond({"models": [{"name": provider.model, "size_bytes": MODEL_BYTES,
                                          "loaded": provider.model in resident}]})
            else:
                self.respond({"error": "unknown route"}, 404)

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, payload))
            if self.path in ("/api/load", "/api/unload"):
                model = payload.get("model")
                if model != provider.model:
                    self.respond({"error": "unknown model"}, 404)
                elif self.path == "/api/load":
                    resident.add(model)
                    self.respond({"model": model, "size_bytes": MODEL_BYTES, "device": "cpu"})
                else:
                    resident.discard(model)
                    self.respond({"model": model, "freed": MODEL_BYTES})
                return
            if self.path not in ("/complete", "/v1/chat/completions"):
                self.respond({"error": "unknown route"}, 404)
                return
            prompt = payload["prompt"] if self.path == "/complete" else payload["messages"][-1]["content"]
            if prompt == "reject":
                self.respond({"error": "backend rejected request"}, 503)
                return
            options = {key: value for key, value in payload.items()
                       if key not in ("model", "prompt", "messages", "stream")}
            if not payload.get("stream"):
                text = provider.complete(prompt, **options)
                self.respond({"text": text, "choices": [{"message": {"content": text}}]})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            if prompt == "bad-event":
                self.wfile.write(b"data: not-json\n\n")
            else:
                for piece in provider.stream(prompt, chunk_size=3, **options):
                    event = {"text": piece, "model": provider.model}
                    self.wfile.write(("data: " + json.dumps(event) + "\n\n").encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(('data: ' + json.dumps({"done": True, "finish_reason": "stop",
                                                       "model": provider.model}) + "\n\n").encode())
            self.wfile.flush()
            self.close_connection = True

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert AtlasClient(url).list_models()[0]["name"] == provider.model
        yield url, provider, requests, resident
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
        assert not thread.is_alive()


def test_functional_offline_provider_routes_and_evaluates_actual_prompts():
    provider = MockProvider(seed="whisp374")
    router = ProviderRouter()
    provider.register(router)
    config, model = router.route("mock")
    assert config.api_style == "mock" and model == provider.model
    runtime = AskRuntime(handler=provider.handler, model=model)
    first, second = runtime.ask("first prompt"), runtime.ask("second prompt")
    assert first.ok and second.ok and first.text != second.text
    assert runtime.ask("first prompt").text == first.text
    assert [call.prompt for call in provider.calls] == ["first prompt", "second prompt", "first prompt"]


def test_v1_and_ask_runtime_make_real_loopback_http_requests(atlas_protocol):
    url, provider, requests, _ = atlas_protocol
    expected = provider.complete("protocol check")
    assert AtlasClient(url).chat(provider.model, "protocol check") == expected
    response = AskRuntime(endpoint=url + "/complete", model=provider.model).ask("protocol check")
    assert response.ok and response.text == expected
    assert requests[0] == ("/v1/chat/completions",
                           {"model": provider.model, "messages": [{"role": "user", "content": "protocol check"}]})
    assert requests[1] == ("/complete", {"prompt": "protocol check", "model": provider.model})


def test_v2_load_stream_callbacks_and_unload_protocol(atlas_protocol):
    url, provider, requests, resident = atlas_protocol
    atlas = Atlas(url, model_dirs=[], timeout=2, max_resident_bytes=MODEL_BYTES)
    record = atlas.load(provider.model)
    assert record.size_bytes == MODEL_BYTES and resident == {provider.model}
    assert atlas.load(provider.model) is record
    assert sum(path == "/api/load" for path, _ in requests) == 1
    observed = []
    tokens = list(atlas.stream("stream check", model=provider.model, max_tokens=8, on_token=observed.append))
    assert observed == tokens and tokens[-1].done and tokens[-1].finish_reason == "stop"
    assert "".join(token.text for token in tokens) == provider.complete("stream check", max_tokens=8)
    assert [token.index for token in tokens] == list(range(len(tokens)))
    assert requests[-1][1]["max_tokens"] == 8 and requests[-1][1]["stream"] is True
    assert atlas.unload(provider.model) == MODEL_BYTES
    assert atlas.loaded() == [] and resident == set()


def test_residency_budget_blocks_load_before_post_request(atlas_protocol):
    url, provider, requests, resident = atlas_protocol
    atlas = Atlas(url, model_dirs=[], timeout=2, max_resident_bytes=MODEL_BYTES - 1)
    with pytest.raises(AtlasError, match="budget"):
        atlas.load(provider.model)
    assert not any(path == "/api/load" for path, _ in requests) and not resident


def test_http_and_malformed_stream_failures_are_explicit(atlas_protocol):
    url, provider, _, _ = atlas_protocol
    with pytest.raises(HTTPError) as error:
        AtlasClient(url).chat(provider.model, "reject")
    assert error.value.code == 503
    atlas = Atlas(url, model_dirs=[], timeout=2)
    with pytest.raises(AtlasError, match="HTTP 503"):
        atlas.ask("reject", model=provider.model)
    with pytest.raises(AtlasError, match="malformed stream"):
        list(atlas.stream("bad-event", model=provider.model))


def _live_url():
    url = os.environ.get("WHISPER_ATLAS_LIVE_URL")
    if not url:
        pytest.skip("optional live ATLAS URL not configured; no live-model claim")
    AIConfig(base_url=url)  # Reject non-local endpoints before sending synthetic prompts.
    return url


def test_optional_live_read_only_catalogue():
    models = AtlasClient(_live_url()).list_models()
    assert isinstance(models, list)
    for model in models:
        assert isinstance(model, dict) and isinstance(model.get("name"), str) and model["name"]


def test_optional_live_explicit_model_generation():
    model = os.environ.get("WHISPER_ATLAS_LIVE_MODEL")
    if not model:
        pytest.skip("optional live generation model not configured")
    response = AtlasClient(_live_url()).chat(model, "Reply with the word hello.")
    assert isinstance(response, str) and response.strip()


def main():
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP374_ATLAS_INTEGRATION_OK")
        print("Live ATLAS/model checks are optional; skipped checks are not live evidence.")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
