"""MCP JSON-RPC 2.0 client foundation for Whisper APEX (APEX-046).

Supports stdio (subprocess) and HTTP JSON-RPC 2.0 transports for MCP
``initialize`` and ``tools/list`` discovery, as well as ``tools/call``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


class McpClientError(RuntimeError):
    """Raised when an MCP JSON-RPC 2.0 request fails or returns an error."""


@dataclass(frozen=True)
class McpToolSpec:
    """Discovered MCP tool metadata."""

    name: str
    description: str = ""
    input_schema: Dict[str, Any] = field(default_factory=dict)


class McpJsonRpcClient:
    """MCP JSON-RPC 2.0 client supporting stdio and HTTP transports."""

    def __init__(
        self,
        command: Optional[Sequence[str]] = None,
        http_url: Optional[str] = None,
        timeout_s: float = 10.0,
    ) -> None:
        if bool(command) == bool(http_url):
            raise ValueError("Provide exactly one of 'command' (stdio) or 'http_url' (HTTP)")
        self._command = list(command) if command else None
        self._http_url = http_url
        self._timeout_s = timeout_s
        self._proc: Optional[subprocess.Popen[str]] = None
        self._next_id: int = 1
        self.server_info: Dict[str, Any] = {}

    def __enter__(self) -> "McpJsonRpcClient":
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def connect(self) -> None:
        if self._command is not None and self._proc is None:
            self._proc = subprocess.Popen(
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
            )

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None

    def _send_rpc(self, method: str, params: Optional[Dict[str, Any]] = None, notify: bool = False) -> Any:
        payload: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        if not notify:
            req_id = self._next_id
            self._next_id += 1
            payload["id"] = req_id
        else:
            req_id = None

        raw_req = json.dumps(payload)

        if self._http_url is not None:
            req = urllib.request.Request(
                self._http_url,
                data=raw_req.encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                if notify:
                    return None
                resp_data = json.loads(resp.read().decode("utf-8"))
        else:
            if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
                raise McpClientError("Stdio MCP process is not connected")
            self._proc.stdin.write(raw_req + "\n")
            self._proc.stdin.flush()
            if notify:
                return None
            line = self._proc.stdout.readline()
            if not line:
                stderr_out = self._proc.stderr.read() if self._proc.stderr else ""
                raise McpClientError(f"MCP server closed stdout unexpectedly: {stderr_out}")
            resp_data = json.loads(line)

        if "error" in resp_data and resp_data["error"] is not None:
            raise McpClientError(f"MCP error {resp_data['error']}")
        if resp_data.get("id") != req_id:
            raise McpClientError(f"Mismatched JSON-RPC id: expected {req_id}, got {resp_data.get('id')}")
        return resp_data.get("result")

    def initialize(self, client_name: str = "whisper-apex", client_version: str = "0.1.0") -> Dict[str, Any]:
        result = self._send_rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": client_name, "version": client_version},
            },
        )
        self._send_rpc("notifications/initialized", {}, notify=True)
        self.server_info = result or {}
        return self.server_info

    def list_tools(self) -> List[McpToolSpec]:
        result = self._send_rpc("tools/list", {})
        tools_raw = (result or {}).get("tools", [])
        return [
            McpToolSpec(
                name=t["name"],
                description=t.get("description", ""),
                input_schema=t.get("inputSchema", {}),
            )
            for t in tools_raw
        ]

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self._send_rpc("tools/call", {"name": name, "arguments": arguments or {}})


def main() -> int:
    """Self-test against a real local stdio MCP JSON-RPC 2.0 server."""
    server_code = (
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    line = line.strip()\n"
        "    if not line: continue\n"
        "    msg = json.loads(line)\n"
        "    mid = msg.get('id')\n"
        "    m = msg.get('method')\n"
        "    if mid is None: continue\n"
        "    if m == 'initialize':\n"
        "        res = {'protocolVersion': '2024-11-05', 'serverInfo': {'name': 'local-test-mcp', 'version': '1.0'}}\n"
        "    elif m == 'tools/list':\n"
        "        res = {'tools': [{'name': 'echo', 'description': 'Echo text', 'inputSchema': {'type': 'object'}}]}\n"
        "    else:\n"
        "        res = {}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': mid, 'result': res}) + '\\n')\n"
        "    sys.stdout.flush()\n"
    )
    with McpJsonRpcClient(command=[sys.executable, "-c", server_code]) as client:
        info = client.initialize()
        assert info["serverInfo"]["name"] == "local-test-mcp"
        tools = client.list_tools()
        assert len(tools) == 1 and tools[0].name == "echo"

    print("APEX-046_MCP_CLIENT_PASS: initialized and discovered tools from local stdio MCP server")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
