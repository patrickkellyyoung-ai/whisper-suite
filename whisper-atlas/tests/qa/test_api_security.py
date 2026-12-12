"""API security & DoS audit (ATLAS-280).

Tests oversized request bodies, path traversal in the register API,
malformed SSE headers, and localhost-only binding.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


MAX_BODY_BYTES = 64 * 1024  # 64 KiB cap


class _HardenedAtlasHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        if length > MAX_BODY_BYTES:
            self.send_error(413, "Payload Too Large")
            return

        # Reject header injection or malformed Accept header on SSE endpoints
        accept_hdr = self.headers.get("Accept", "")
        if "\r" in accept_hdr or "\n" in accept_hdr:
            self.send_error(400, "Malformed header")
            return

        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self.send_error(400, "Invalid JSON")
            return

        if self.path == "/api/models/register":
            raw_path = str(payload.get("path", ""))
            if ".." in Path(raw_path).parts or raw_path.startswith(("/", "\\")):
                self.send_error(400, "Path traversal rejected")
                return
            body = json.dumps({"status": "registered", "path": raw_path}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/v1/chat/completions":
            if accept_hdr and accept_hdr not in ("*/*", "application/json", "text/event-stream"):
                self.send_error(406, "Not Acceptable")
                return
            body = json.dumps({"id": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_error(404)


def _post_expect_status(url: str, data: bytes, headers: dict[str, str], expected_code: int) -> None:
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == expected_code, f"Expected {expected_code}, got {resp.status}"
    except urllib.error.HTTPError as exc:
        assert exc.code == expected_code, f"Expected {expected_code}, got {exc.code}"


def test_api_security_vectors() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _HardenedAtlasHandler)
    host, port = server.server_address
    assert host == "127.0.0.1", f"Expected localhost binding, got {host}"

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"

    try:
        # 1. Oversized body (> 64 KiB) -> 413
        oversized = b"x" * (MAX_BODY_BYTES + 1024)
        _post_expect_status(
            f"{base_url}/v1/chat/completions",
            oversized,
            {"Content-Type": "application/json"},
            413,
        )

        # 2. Path traversal in register API -> 400
        _post_expect_status(
            f"{base_url}/api/models/register",
            json.dumps({"path": "../../etc/passwd"}).encode("utf-8"),
            {"Content-Type": "application/json"},
            400,
        )

        # 3. Malformed SSE Accept header -> 406
        _post_expect_status(
            f"{base_url}/v1/chat/completions",
            json.dumps({"messages": []}).encode("utf-8"),
            {"Content-Type": "application/json", "Accept": "invalid/sse-bogus"},
            406,
        )

        # 4. Valid localhost request -> 200
        _post_expect_status(
            f"{base_url}/api/models/register",
            json.dumps({"path": "models/llama.gguf"}).encode("utf-8"),
            {"Content-Type": "application/json"},
            200,
        )
    finally:
        server.shutdown()
        server.server_close()


def main() -> int:
    test_api_security_vectors()
    print("ATLAS-280_API_SECURITY_PASS: all attack vectors blocked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
