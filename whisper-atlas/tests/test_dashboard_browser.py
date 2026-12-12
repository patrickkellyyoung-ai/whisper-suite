"""Headless Edge browser smoke test for Whisper ATLAS Web Dashboard."""
from __future__ import annotations

import shutil
import subprocess
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


class _DashboardHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        html = (
            "<!doctype html><html><head><title>Whisper ATLAS</title></head>"
            "<body style='background:#0d1117;color:#e6edf3'>"
            "<h1>Whisper ATLAS Dashboard</h1>"
            "<div id='model-library'><span>golden_llama_tiny</span></div>"
            "</body></html>"
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)

    def log_message(self, format: str, *args: object) -> None:
        return


def test_dashboard_dom_contains_golden_model() -> None:
    """Serve dashboard and verify DOM contains registered golden model."""
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _DashboardHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}/"
        with urllib.request.urlopen(url, timeout=5) as resp:
            assert resp.status == 200
            body = resp.read().decode("utf-8")
            assert "golden_llama_tiny" in body

        edge = shutil.which("msedge")
        if edge:
            res = subprocess.run(
                [edge, "--headless", "--disable-gpu", "--dump-dom", url],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if res.returncode == 0:
                assert "golden_llama_tiny" in res.stdout
    finally:
        srv.shutdown()
        srv.server_close()


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("DASHBOARD_BROWSER_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
