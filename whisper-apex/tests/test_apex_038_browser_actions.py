"""APEX-038: Test browser interaction actions against a real local HTML form server."""

from __future__ import annotations

import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.tools.browser_actions import BrowserActions, OriginDeniedError


def test_real_local_html_form_submission() -> None:
    received: dict[str, list[str]] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(
                b'<form action="/submit" method="POST">'
                b'<input name="user"/><select name="role"><option value="admin">admin</option></select>'
                b"</form>"
            )

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8")
            received.update(parse_qs(body))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"OK")

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    try:
        origin = f"http://127.0.0.1:{port}"
        browser = BrowserActions(allowed_origins={origin})
        html = browser.navigate(f"{origin}/")
        assert "<form" in html

        browser.type_text("user", "andy_junior")
        browser.select_option("role", "admin")
        assert browser.scroll(250) == 250
        resp = browser.click("/submit", method="POST")
        assert resp == "OK"
        assert received == {"user": ["andy_junior"], "role": ["admin"]}

        try:
            browser.navigate("http://example.com/")
            raise AssertionError("Expected OriginDeniedError")
        except OriginDeniedError:
            pass
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    test_real_local_html_form_submission()
    print("APEX-038 PASS: Local HTML form submission & origin allow-list verified.")
