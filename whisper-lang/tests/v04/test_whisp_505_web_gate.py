"""WHISP-505: 1-File Web App gate QA.

Gate criteria for a F3-A one-file web app, verified end-to-end over
real HTTP:

1. Single artifact: the whole app is one HTML file (the WHISP-500
   ATLAS chat page) — no external scripts/styles/images to fetch.
2. Servable: served by a plain static HTTP server on an ephemeral
   port, ``GET /`` returns 200 with the widget markup intact.
3. Streaming contract: a fake ATLAS backend emitting SSE deltas over
   HTTP is consumed by ``web.atlas_chat.stream_chat`` and reassembles
   the exact reply — the same grammar the browser widget parses.
4. Safety: model names/titles are escaped; chat output is rendered
   via textContent in the shipped JS (no innerHTML sinks for data).
5. Size gate: the single file stays a sane one-file size (< 200 KB).
"""
import http.server
import json
import sys
import threading
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.atlas_widget import (  # noqa: E402
    AtlasChatConfig, collect_chat, parse_sse_stream, render_page,
)

MAX_FILE_BYTES = 200 * 1024


def _page() -> str:
    return render_page(
        AtlasChatConfig(base_url="http://127.0.0.1:11435", title="Gate <App>"),
        models=[{"name": "gate-model"}, {"name": "evil<script>"}],
        selected_model="gate-model",
    )


def test_single_file_self_contained():
    page = _page()
    assert page.startswith("<!DOCTYPE html>")
    # No external resources: the one file must work offline-of-CDN.
    lowered = page.lower()
    for forbidden in ("<script src=", "<link", "<img", "@import",
                      "https://cdn", "http://cdn"):
        assert forbidden not in lowered, forbidden
    assert 'id="atlas-model"' in page and 'id="atlas-log"' in page
    # Title escaped at render time.
    assert "<title>Gate <App></title>" not in page
    assert "&lt;App&gt;" in page
    assert "evil<script>" not in page
    assert len(page.encode("utf-8")) < MAX_FILE_BYTES


class _StaticHandler(http.server.BaseHTTPRequestHandler):
    page_bytes = b""

    def do_GET(self):  # noqa: N802 - stdlib handler API
        if self.path not in ("/", "/index.html"):
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(self.page_bytes)))
        self.end_headers()
        self.wfile.write(self.page_bytes)

    def log_message(self, *args):  # keep test output clean
        pass


class _SseAtlasHandler(http.server.BaseHTTPRequestHandler):
    # Fake ATLAS backend: POST /v1/chat/completions -> streamed SSE.
    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        assert body["stream"] is True
        chunks = [
            b'data: {"choices":[{"delta":{"content":"gate "}}]}\n',
            b'data: {"choices":[{"delta":{"content":"passed"}}]}\n',
            b"data: [DONE]\n",
        ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for chunk in chunks:
            self.wfile.write(chunk)
            self.wfile.flush()

    def log_message(self, *args):
        pass


@pytest.fixture()
def static_server():
    handler = type("H", (_StaticHandler,), {"page_bytes": _page().encode("utf-8")})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture()
def sse_server():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SseAtlasHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_served_over_http_intact(static_server):
    with urllib.request.urlopen(static_server + "/", timeout=10) as resp:
        assert resp.status == 200
        assert resp.headers.get_content_type() == "text/html"
        body = resp.read().decode("utf-8")
    assert 'id="atlas-model"' in body
    assert "gate-model" in body
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(static_server + "/nope", timeout=10)
    assert caught.value.code == 404


def test_sse_streaming_contract_over_http(sse_server):
    reply = collect_chat(
        sse_server, "gate-model",
        [{"role": "user", "content": "run the gate"}])
    assert reply == "gate passed"


def test_widget_js_safety_invariants():
    page = _page()
    # Chat rendering goes through textContent; data never hits innerHTML.
    assert "textContent" in page
    assert ".innerHTML" not in page.replace("innerHTML = \"\"", "")
    # The streaming reader + SSE handling must be present in the file.
    assert "getReader()" in page and '[DONE]' in page
    assert '"stream": true' not in page  # JS builds it as stream: true
    assert "stream: true" in page


def test_parse_sse_buffered_partial_chunks():
    chunks = [b'data: {"choices":[{"delta":{"content":"a', b'b"}}]}\n',
              b"\n", b"data: [DONE]\n"]
    assert list(parse_sse_stream(chunks)) == ["ab"]


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: one-file app served intact over HTTP; SSE contract reassembles reply")
        print("WHISP-505 PASS: 1-File Web App Gate QA")
    raise SystemExit(rc)
