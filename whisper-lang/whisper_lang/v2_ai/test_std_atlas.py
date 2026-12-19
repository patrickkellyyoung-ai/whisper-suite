"""Loopback integration tests for the real Whisper std.atlas HTTP boundary."""
from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Event, Thread

import pytest

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.v2_ai import std_atlas
from whisper_lang.v2_ai.std_embed import embed
from whisper_lang.vm.full_runtime import run_whisper_program


@pytest.fixture
def atlas():
    calls = []
    waiting = Event()
    release = Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, self.headers["Content-Type"], payload))
            model = payload["model"]
            if model == "stall":
                waiting.set()
                release.wait(timeout=3)
                return
            status, body = 200, b""
            if model == "busy":
                status, body = 429, b'{"error":"private model capacity details"}'
            elif model == "malformed":
                body = b'{"choices":'
            elif model == "oversized":
                body = json.dumps({"choices": [{"message": {"content": "x" * 512}}]}).encode()
            elif self.path.endswith("/embeddings"):
                body = b'{"data":[{"index":0,"embedding":[0.25,0.5,-1]}]}'
            else:
                body = json.dumps({"choices": [{"message": {"content": payload["messages"][0]["content"]}}]}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", calls, waiting
    finally:
        release.set()
        server.shutdown()
        thread.join(timeout=3)
        server.server_close()


def test_std_namespace_and_prefixed_endpoint_work_for_chat_and_embeddings(atlas, monkeypatch):
    endpoint, calls, _ = atlas
    monkeypatch.setenv("WHISPER_ATLAS_URL", f"{endpoint}/atlas/gateway/")
    source = (
        "import std.atlas as atlas\n"
        "fn main():\n"
        "    let reply = atlas.infer(\"chat\", query)\n"
        "    return [reply, atlas.embed(\"embed\", reply)]\n"
    )
    query = "cafe\N{COMBINING ACUTE ACCENT}: matrix"
    value, _, _ = run_whisper_program(source, extra_env={"query": query})
    assert value == [query, [0.25, 0.5, -1.0]]
    assert calls == [
        ("/atlas/gateway/v1/chat/completions", "application/json", {
            "model": "chat", "messages": [{"role": "user", "content": query}], "stream": False,
        }),
        ("/atlas/gateway/v1/embeddings", "application/json", {
            "model": "embed", "input": query, "encoding_format": "float",
        }),
    ]


def test_malformed_and_oversized_http_payloads_are_not_treated_as_results(atlas, monkeypatch):
    endpoint, calls, _ = atlas
    with pytest.raises(std_atlas.AtlasInferenceError, match="response is not valid JSON"):
        embed("malformed", "hello", base_url=endpoint)
    monkeypatch.setattr(std_atlas, "_MAX_REPLY_BYTES", 128)
    with pytest.raises(std_atlas.AtlasInferenceError, match="response exceeds the reply limit"):
        std_atlas.infer("oversized", "hello", base_url=endpoint)
    assert [payload["model"] for _, _, payload in calls] == ["malformed", "oversized"]


def test_busy_response_is_not_retried_and_times_out_waiting_for_headers(atlas):
    endpoint, calls, waiting = atlas
    with pytest.raises(std_atlas.AtlasInferenceError, match="ATLAS returned HTTP 429") as busy:
        std_atlas.infer("busy", "hello", base_url=endpoint)
    assert "private model capacity" not in str(busy.value)
    with pytest.raises(std_atlas.AtlasInferenceError, match=r"(?i)transport failed:.*timed out"):
        std_atlas.infer("stall", "hello", base_url=endpoint, timeout=0.25)
    assert waiting.is_set()
    assert [payload["model"] for _, _, payload in calls] == ["busy", "stall"]


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-039-R2 ATLAS INTEGRATION PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
