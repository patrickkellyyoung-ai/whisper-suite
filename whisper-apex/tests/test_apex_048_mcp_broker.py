"""APEX-048 authorization tests using a real local HTTP MCP JSON-RPC server."""
from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.tools.mcp_broker import McpPermissionBroker, PermissionRule  # noqa: E402
from apex.tools.mcp_client import McpJsonRpcClient  # noqa: E402


class McpHandler(BaseHTTPRequestHandler):
    calls: list[dict] = []

    def log_message(self, _format, *_args):
        pass

    def do_POST(self):  # noqa: N802
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        if "id" not in request:
            self.send_response(202)
            self.end_headers()
            return
        method = request["method"]
        if method == "initialize":
            result = {"protocolVersion": "2024-11-05", "serverInfo": {"name": "test-mcp", "version": "1"}}
        elif method == "tools/list":
            result = {"tools": [{"name": "read_note", "inputSchema": {"type": "object"}}]}
        elif method == "tools/call":
            McpHandler.calls.append(request["params"])
            args = request["params"].get("arguments", {})
            result = {"content": [{"type": "text", "text": f"read:{args.get('uri', '')}"}],
                      "isError": False}
        else:
            result = {}
        raw = json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


@pytest.fixture
def mcp_client():
    McpHandler.calls = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), McpHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = McpJsonRpcClient(http_url=f"http://127.0.0.1:{server.server_port}", timeout_s=2)
    try:
        info = client.initialize()
        assert info["serverInfo"]["name"] == "test-mcp"
        assert client.list_tools()[0].name == "read_note"
        yield client
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_authorized_agent_server_tool_resource_invokes_real_mcp_tool(mcp_client):
    broker = McpPermissionBroker([
        PermissionRule("allow", agent="opal", server="notes", tool="read_*",
                       resource="workspace://public/*"),
    ])
    result = broker.call_tool(mcp_client, agent="Opal", server="notes", tool="read_note",
                              arguments={"uri": "workspace://public/brief.md"})
    assert result.ok is True
    assert result.output == "read:workspace://public/brief.md"
    assert result.metadata["authorization"] == "matched allow rule for every resource"
    assert McpHandler.calls == [{"name": "read_note", "arguments": {"uri": "workspace://public/brief.md"}}]


@pytest.mark.parametrize("agent,server,tool,args", [
    ("intruder", "notes", "read_note", {"uri": "workspace://public/a.md"}),
    ("Opal", "other-server", "read_note", {"uri": "workspace://public/a.md"}),
    ("Opal", "notes", "write_note", {"uri": "workspace://public/a.md"}),
    ("Opal", "notes", "read_note", {"uri": "workspace://private/a.md"}),
])
def test_unmatched_agent_server_tool_or_resource_is_blocked_without_call(
        mcp_client, agent, server, tool, args):
    broker = McpPermissionBroker([
        PermissionRule("allow", agent="opal", server="notes", tool="read_*",
                       resource="workspace://public/*"),
    ])
    before = len(McpHandler.calls)
    result = broker.call_tool(mcp_client, agent=agent, server=server, tool=tool, arguments=args)
    assert result.ok is False
    assert result.metadata["code"] == "MCP_PERMISSION_DENIED"
    assert len(McpHandler.calls) == before


def test_explicit_deny_overrides_allow_and_all_resources_must_be_allowed(mcp_client):
    broker = McpPermissionBroker([
        PermissionRule("allow", agent="*", server="notes", tool="read_*",
                       resource="workspace://public/*"),
        PermissionRule("deny", agent="opal", server="notes", tool="read_note",
                       resource="workspace://private/*"),
    ])
    blocked = broker.call_tool(mcp_client, agent="opal", server="notes", tool="read_note",
                               arguments={"uri": "workspace://private/secret.md"})
    assert blocked.ok is False
    assert "deny" in blocked.error
    mixed = broker.authorize("opal", "notes", "read_note", {
        "items": [{"uri": "workspace://public/a.md"}, {"uri": "workspace://outside/b.md"}]
    })
    assert mixed.allowed is False


def test_missing_identity_is_denied():
    result = McpPermissionBroker([PermissionRule("allow")]).authorize("", "notes", "read_note")
    assert result.allowed is False
    assert "required" in result.reason


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("APEX-048_MCP_BROKER_TESTS_OK")
    raise SystemExit(rc)
