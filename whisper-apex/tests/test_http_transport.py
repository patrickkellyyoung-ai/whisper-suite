"""Tests for APEX2-032-R2 HTTP + SSE / Streamable-HTTP MCP client transport."""
import http.server
import json
import os
import sys
import threading
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from apex.mcp_client.http_transport import HttpMcpTransport, McpTransportError, parse_sse_lines


class _MockMcpHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        req_json = json.loads(self.rfile.read(length).decode("utf-8"))
        method = req_json.get("method")

        if method == "tools/list":
            body = json.dumps({"jsonrpc": "2.0", "id": req_json.get("id"), "result": {"tools": ["ping"]}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Mcp-Session-Id", "sess-abc-123")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif method == "tools/call":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            msg1 = json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 50}})
            msg2 = json.dumps({"jsonrpc": "2.0", "id": req_json.get("id"), "result": {"ok": True, "session": self.headers.get("Mcp-Session-Id")}})
            self.wfile.write(f"event: message\ndata: {msg1}\n\n".encode("utf-8"))
            self.wfile.write(f"event: message\ndata: {msg2}\n\n".encode("utf-8"))
        else:
            self.send_response(400)
            self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return


class TestHttpMcpTransport(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockMcpHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_sse_parser(self) -> None:
        lines = [b": comment\n", b"event: custom\n", b"id: 7\n", b"data: hello\n", b"data: world\n", b"\n"]
        evts = list(parse_sse_lines(iter(lines)))
        self.assertEqual(len(evts), 1)
        self.assertEqual(evts[0], {"event": "custom", "id": "7", "data": "hello\nworld"})

    def test_json_and_sse_roundtrip_with_session(self) -> None:
        t = HttpMcpTransport(f"http://127.0.0.1:{self.port}/mcp")
        r1 = t.send_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        self.assertEqual(r1["result"]["tools"], ["ping"])
        self.assertEqual(t.session_id, "sess-abc-123")

        seen = []
        r2 = t.send_request({"jsonrpc": "2.0", "id": 2, "method": "tools/call"}, on_sse_event=seen.append)
        self.assertEqual(len(seen), 2)
        self.assertTrue(r2["result"]["ok"])
        self.assertEqual(r2["result"]["session"], "sess-abc-123")

        t.close()
        with self.assertRaises(McpTransportError):
            t.send_request({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})


if __name__ == "__main__":
    res = unittest.main(exit=False)
    if res.result.wasSuccessful():
        print("PASS: APEX2-032-R2 http_transport.py JSON-RPC, SSE, and session tests passed.")
    else:
        sys.exit(1)
