"""WHISP-093: Test Whisper ATLAS native client stdlib module against local HTTP server."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.atlas_client import connect


def test_atlas_client_local_server() -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"models": [{"model_id": "llama-tiny"}]}).encode("utf-8"))

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            reply = f"echo:{body['model']}:{body['messages'][0]['content']}"
            self.wfile.write(json.dumps({"choices": [{"message": {"content": reply}}]}).encode("utf-8"))

        def log_message(self, format: str, *args: object) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        client = connect(f"http://127.0.0.1:{port}")
        models = client.list_models()
        assert len(models) == 1 and models[0]["model_id"] == "llama-tiny"
        out = client.chat("llama-tiny", "hi")
        assert out == "echo:llama-tiny:hi"
    finally:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    test_atlas_client_local_server()
    print("WHISP-093 PASS: AtlasClient list_models and chat contract verified.")
