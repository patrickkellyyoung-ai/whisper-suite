import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable


class MockMCPServer:
    """Mock MCP JSON-RPC 2.0 server supporting stdio & HTTP transports for CI testing."""

    def __init__(self, server_name: str = "mock-mcp-ci", version: str = "1.0.0"):
        self.server_name = server_name
        self.version = version
        self.tools: dict[str, dict] = {}
        self.tool_handlers: dict[str, Callable[[dict], dict]] = {}
        self.resources: dict[str, dict] = {}
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def register_tool(
        self,
        name: str,
        description: str,
        input_schema: dict,
        handler: Callable[[dict], dict],
    ) -> None:
        self.tools[name] = {
            "name": name,
            "description": description,
            "inputSchema": input_schema,
        }
        self.tool_handlers[name] = handler

    def register_resource(self, uri: str, name: str, text: str, mime_type: str = "text/plain") -> None:
        self.resources[uri] = {
            "uri": uri,
            "name": name,
            "mimeType": mime_type,
            "text": text,
        }

    def handle_rpc(self, req: dict) -> dict:
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": self.server_name, "version": self.version},
                    "capabilities": {"tools": {}, "resources": {}},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": list(self.tools.values())}}
        if method == "tools/call":
            tname = params.get("name")
            if tname not in self.tool_handlers:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {tname}"}}
            out = self.tool_handlers[tname](params.get("arguments") or {})
            return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": json.dumps(out)}]}}
        if method == "resources/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "resources": [
                        {"uri": r["uri"], "name": r["name"], "mimeType": r["mimeType"]}
                        for r in self.resources.values()
                    ]
                },
            }
        if method == "resources/read":
            uri = params.get("uri")
            if uri not in self.resources:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32002, "message": f"Resource not found: {uri}"}}
            r = self.resources[uri]
            return {"jsonrpc": "2.0", "id": req_id, "result": {"contents": [r]}}

        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def process_stdio_lines(self, lines: list[str]) -> list[str]:
        responses = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            resp = self.handle_rpc(req)
            responses.append(json.dumps(resp))
        return responses

    def start_http(self, host: str = "127.0.0.1", port: int = 0) -> int:
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8")
                req = json.loads(body)
                resp = server_ref.handle_rpc(req)
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format, *args):
                pass

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        actual_port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return actual_port

    def stop_http(self) -> None:
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
