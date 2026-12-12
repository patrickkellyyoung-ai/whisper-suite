"""Acceptance test for APEX-036: Isolated browser session manager."""

from __future__ import annotations

import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from apex.tools.browser_session import BrowserSession  # noqa: E402


class _OkHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = b"<html><head><title>APEX-036</title></head><body>OK</body></html>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


def test_browser_session_navigates_local_http_and_closes_cleanly() -> None:
    server = HTTPServer(("127.0.0.1", 0), _OkHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    session = BrowserSession()
    try:
        info = session.start()
        assert session.is_running()
        assert info.pid > 0

        url = f"http://127.0.0.1:{port}/"
        target = session.navigate(url)
        assert target.get("url", "").startswith(url)

        targets = session.list_targets()
        assert any(t.get("url", "").startswith(url) for t in targets)
    finally:
        session.close()
        server.shutdown()
        server.server_close()

    assert not session.is_running()
    assert not os.path.exists(session.user_data_dir)


if __name__ == "__main__":
    test_browser_session_navigates_local_http_and_closes_cleanly()
    print("APEX-036 PASS: isolated browser session navigated local HTTP and closed cleanly.")
