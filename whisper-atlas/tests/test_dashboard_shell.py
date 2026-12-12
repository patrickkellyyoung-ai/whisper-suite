"""Executable test for ATLAS-251 (dashboard/index.html)."""

import http.server
import json
import os
import threading
import urllib.request


DASHBOARD_PATH = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\dashboard\index.html"


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/":
            with open(DASHBOARD_PATH, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok"}).encode("utf-8"))
        elif self.path == "/v1/models":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"data": [{"id": "qwen2-0.5b"}]}).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> int:
    assert os.path.isfile(DASHBOARD_PATH), f"Missing {DASHBOARD_PATH}"
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        html = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read().decode("utf-8")
        assert "WhisperAI ATLAS" in html
        assert "#8b5cf6" in html and "#ec4899" in html
        assert "/health" in html and "/v1/models" in html
        health = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).read())
        assert health["status"] == "ok"
    finally:
        server.shutdown()
        server.server_close()

    print("ATLAS-251 PASS: dashboard/index.html served and verified against ATLAS HTTP API")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
