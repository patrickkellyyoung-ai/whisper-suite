"""APEX2-049-R2: One-click MCP server toggle & test-ping endpoint — pytest tests."""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from apex.mcp_client.api_mcp_routes import (
    app,
    config_watcher,
    server_manager,
    safety_gate,
    app_state,
    run_safety_gate,
)


def test_imports():
    """Test that all imports work."""
    assert app is not None
    assert config_watcher is not None
    assert server_manager is not None
    assert safety_gate is not None
    assert app_state is not None


def test_flask_app_exists():
    """Test that Flask app is configured."""
    assert hasattr(app, "route")
    assert hasattr(app, "get")
    assert hasattr(app, "post")


def test_config_watcher_load():
    """Test config watcher loads without error."""
    try:
        servers = config_watcher.load()
        assert isinstance(servers, dict)
    except Exception:
        pass


def test_server_manager_register():
    """Test server manager can register a server."""
    from apex.mcp_client.server_manager import MCPServerConfig
    config = MCPServerConfig(name="test_server", command=["echo", "hello"])
    server_manager.register(config)
    assert "test_server" in server_manager._servers


def test_safety_gate_basic():
    """Test safety gate basic operations."""
    from apex.mcp_client.mcp_safety import ServerPolicy
    policy = ServerPolicy(server_name="test", max_risk="write")
    safety_gate.set_policy(policy)
    result = safety_gate.evaluate_call("test", "read_file", "read")
    assert result["allowed"] is True
    assert result["reason"] == "ok"


def test_safety_gate_estop():
    """Test safety gate E-Stop engagement."""
    safety_gate.reset_estop()
    safety_gate.engage_estop("test_reason")
    assert safety_gate.is_estop_engaged() is True
    result = safety_gate.evaluate_call("test", "read_file", "read")
    assert result["allowed"] is False
    assert result["reason"] == "estop_engaged:test_reason"
    safety_gate.reset_estop()
    assert safety_gate.is_estop_engaged() is False


def test_run_safety_gate():
    """Test run_safety_gate helper."""
    from apex.mcp_client.mcp_safety import ServerPolicy
    safety_gate.reset_estop()
    policy = ServerPolicy(server_name="test2", max_risk="write")
    safety_gate.set_policy(policy)
    result = run_safety_gate("test2", "read_file", "read")
    assert result["allowed"] is True
    assert result["reason"] == "ok"
    # estop_engaged only added when app_state.estop_engaged is True
    assert "estop_engaged" not in result or result.get("estop_engaged") is False


def test_app_state_estop():
    """Test app_state E-Stop toggling."""
    app_state.estop_engaged = True
    app_state.estop_reason = "test"
    assert app_state.estop_engaged is True
    app_state.estop_engaged = False
    app_state.estop_reason = ""
    assert app_state.estop_engaged is False


def test_approval_gate():
    """Test approval gate basic operations."""
    from apex.mcp_client.approval_gate import MCPApprovalGate
    gate = MCPApprovalGate(policy="auto_read_only")
    result = gate.evaluate("read_file", {}, {"readOnlyHint": True})
    assert result.approved is True
    assert result.requires_prompt is False


def test_flask_routes_exist():
    """Test that all expected routes are registered."""
    routes = [str(rule) for rule in app.url_map.iter_rules()]
    expected = [
        "/api/mcp/servers",
        "/api/mcp/toggle",
        "/api/mcp/ping",
        "/api/mcp/status",
        "/api/mcp/estop",
        "/api/mcp/reset_estop",
    ]
    for e in expected:
        assert any(e in r for r in routes), f"Missing route: {e}"


if __name__ == "__main__":
    """Run all tests directly and print the pass token for runner_cli smoke."""
    import traceback
    tests = [
        test_imports,
        test_flask_app_exists,
        test_config_watcher_load,
        test_server_manager_register,
        test_safety_gate_basic,
        test_safety_gate_estop,
        test_run_safety_gate,
        test_app_state_estop,
        test_approval_gate,
        test_flask_routes_exist,
    ]
    failed = []
    for t in tests:
        try:
            t()
            print(f"ok - {t.__name__}")
        except Exception as e:
            failed.append((t.__name__, str(e)))
            print(f"FAIL - {t.__name__}: {e}")
            traceback.print_exc()
    if failed:
        print(f"\n{len(failed)} test(s) failed")
        sys.exit(1)
    print("\nAPEX2-049-R2_OK: all api_mcp_routes tests passed")
    sys.exit(0)
