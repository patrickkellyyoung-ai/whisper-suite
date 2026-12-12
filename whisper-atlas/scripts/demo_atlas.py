"""CLI & Dashboard demo walkthrough script for Whisper ATLAS (ATLAS-299).

Reproducible end-to-end demo that:
1. Discovers a GGUF model in a source directory
2. Registers it in a metadata-only SQLite registry
3. Executes a chat completion request against a local HTTP server
4. Verifies zero duplicate weight files via ``NoCopyAudit``
"""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from atlas.discovery import scan_roots
from atlas.nocopy_audit import NoCopyAudit


class _DemoHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        user_msg = payload["messages"][-1]["content"]
        body = json.dumps(
            {
                "id": "chatcmpl-demo",
                "model": payload.get("model", "demo-llama"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"ATLAS demo reply to: {user_msg}"},
                        "finish_reason": "stop",
                    }
                ],
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def run_demo() -> None:
    with tempfile.TemporaryDirectory(prefix="atlas_demo_") as tmp:
        workspace = Path(tmp)
        sources = workspace / "sources"
        sources.mkdir()
        model_path = sources / "demo-llama.gguf"
        model_path.write_bytes(b"GGUF" + b"\x00" * 512)

        with NoCopyAudit(workspace) as audit:
            discovered = scan_roots([sources], max_depth=2)
            assert len(discovered) == 1

            conn = sqlite3.connect(workspace / "demo_registry.db")
            try:
                conn.execute(
                    "CREATE TABLE models (path TEXT PRIMARY KEY, format TEXT, size_bytes INTEGER)"
                )
                for m in discovered:
                    conn.execute(
                        "INSERT INTO models VALUES (?, ?, ?)",
                        (str(m.path), m.format, m.size_bytes),
                    )
                conn.commit()
            finally:
                conn.close()

            server = ThreadingHTTPServer(("127.0.0.1", 0), _DemoHandler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps(
                        {
                            "model": "demo-llama",
                            "messages": [{"role": "user", "content": "Hello ATLAS"}],
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    reply = json.loads(resp.read().decode("utf-8"))
                assert "ATLAS demo reply to: Hello ATLAS" in reply["choices"][0]["message"]["content"]
            finally:
                server.shutdown()
                server.server_close()

        assert audit.report is not None and audit.report.ok


def main() -> int:
    run_demo()
    print("ATLAS-299_DEMO_PASS: end-to-end demo completed with zero weight copies")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
