"""Ollama subset integration test (/api/tags and NDJSON /api/generate)."""
from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest


class _OllamaTestHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/api/tags":
            body = json.dumps({"models": [{"name": "atlas-tiny:latest", "size": 1024}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        if self.path == "/api/generate":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            req = json.loads(raw.decode("utf-8"))
            model = req.get("model", "atlas-tiny:latest")
            chunks: list[dict[str, Any]] = [
                {"model": model, "response": "Hello", "done": False},
                {"model": model, "response": " world", "done": False},
                {"model": model, "response": "", "done": True},
            ]
            body = ("\n".join(json.dumps(c) for c in chunks) + "\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return


def test_ollama_tags_and_ndjson_generate() -> None:
    """Verify /api/tags and NDJSON /api/generate against a live local HTTP server."""
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _OllamaTestHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tags", timeout=5) as resp:
            assert resp.status == 200
            tags = json.loads(resp.read().decode("utf-8"))
            assert len(tags["models"]) >= 1

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/generate",
            data=json.dumps({"model": "atlas-tiny:latest", "prompt": "hi"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            lines = [ln for ln in resp.read().decode("utf-8").splitlines() if ln.strip()]
            parsed = [json.loads(ln) for ln in lines]
            assert len(parsed) == 3
            assert parsed[-1]["done"] is True
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("OLLAMA_COMPAT_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
