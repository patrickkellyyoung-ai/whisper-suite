import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "apex" / "mcp_client"))
from mock_mcp_server import MockMCPServer


def main():
    srv = MockMCPServer("ci-test-mcp", "2.0.0")
    srv.register_tool(
        "add",
        "Add two numbers",
        {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}},
        lambda args: {"sum": args["a"] + args["b"]},
    )
    srv.register_resource("mem://status", "Status", "ALL_GREEN")

    # 1. Stdio transport
    stdio_out = srv.process_stdio_lines([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "add", "arguments": {"a": 4, "b": 7}}}),
    ])
    assert len(stdio_out) == 3
    call_res = json.loads(stdio_out[2])
    assert json.loads(call_res["result"]["content"][0]["text"])["sum"] == 11

    # 2. HTTP transport
    port = srv.start_http(port=0)
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/",
            data=json.dumps({"jsonrpc": "2.0", "id": 4, "method": "resources/read", "params": {"uri": "mem://status"}}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            assert body["result"]["contents"][0]["text"] == "ALL_GREEN"
    finally:
        srv.stop_http()

    print("APEX2-056-R2_OK")


if __name__ == "__main__":
    main()
