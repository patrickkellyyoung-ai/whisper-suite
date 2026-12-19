"""Tests for MCP Server Lifecycle Manager (APEX2-033-R2)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from apex.mcp_client.server_manager import MCPServerConfig, MCPServerManager


def test_lifecycle_start_health_restart_stop():
    mgr = MCPServerManager()
    mgr.register(MCPServerConfig(
        name="echo_mcp",
        command=[sys.executable, "-c", "import time; time.sleep(10)"],
        max_restarts=2,
    ))

    started = mgr.start("echo_mcp")
    assert started["status"] == "running"
    pid1 = started["pid"]

    hc = mgr.health_check("echo_mcp")
    assert hc["healthy"] is True
    assert hc["pid"] == pid1

    restarted = mgr.restart("echo_mcp")
    assert restarted["status"] == "running"
    assert restarted["restart_count"] == 1

    stopped = mgr.stop("echo_mcp")
    assert stopped["status"] == "stopped"
    assert mgr.health_check("echo_mcp")["healthy"] is False


if __name__ == "__main__":
    test_lifecycle_start_health_restart_stop()
    print("APEX2-033-R2_PASS: all server_manager lifecycle tests passed")
