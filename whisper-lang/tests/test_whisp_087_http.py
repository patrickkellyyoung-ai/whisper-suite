"""WHISP-087: Stdlib HTTP client acceptance test.

Calls a real local ephemeral HTTP test server.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.http_lib import get, post, TcpSocket  # noqa: E402


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, _format, *_args):
        pass

    def do_GET(self):
        body = json.dumps({"hello": "world"}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        data = self.rfile.read(length) if length else b""
        body = json.dumps({"echo": data.decode("utf-8")}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _start_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_get_returns_ok():
    server, thread = _start_server()
    try:
        url = f"http://127.0.0.1:{server.server_port}/"
        result = get(url)
        assert result.is_ok()
        resp = result.unwrap()
        assert resp.status_code == 200
        data = json.loads(resp.body)
        assert data["hello"] == "world"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_post_echoes():
    server, thread = _start_server()
    try:
        url = f"http://127.0.0.1:{server.server_port}/"
        result = post(url, data="ping")
        assert result.is_ok()
        resp = result.unwrap()
        data = json.loads(resp.body)
        assert data["echo"] == "ping"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_tcp_socket_lifecycle():
    server, thread = _start_server()
    try:
        sock = TcpSocket("127.0.0.1", server.server_port, timeout=2)
        # Send a minimal HTTP request
        req = b"GET / HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n"
        sent = sock.send(req)
        assert sent.is_ok()
        assert sent.unwrap() == len(req)
        received = sock.recv(4096)
        assert received.is_ok()
        assert b"200" in received.unwrap()
        closed = sock.close()
        assert closed.is_ok()
        # Double close returns Err
        closed2 = sock.close()
        assert closed2.is_err()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_get_unreachable_returns_err():
    result = get("http://127.0.0.1:1/", timeout=0.5)
    assert result.is_err()


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
