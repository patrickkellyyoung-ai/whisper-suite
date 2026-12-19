"""
APEX2-049-R2: One-click MCP server toggle & test-ping endpoint (/api/mcp/*)
Whisper APEX v2.0 Studio — Pillar 2: Native MCP Client & External Tool Bridge

Implements a Flask-based HTTP endpoint that provides:
  1. GET  /api/mcp/servers      — list registered MCP servers + health
  2. POST /api/mcp/toggle       — start/stop a named MCP server
  3. POST /api/mcp/ping         — health-ping a named MCP server
  4. GET  /api/mcp/status       — global E-Stop + per-server policy status

Uses the existing APEX MCP infrastructure:
  - MCPConfigWatcher (config_watcher.py) for config file hot-reload
  - MCPServerManager (server_manager.py) for lifecycle management
  - MCPSafetyGate (mcp_safety.py) for risk policy enforcement
  - MCPApprovalGate (approval_gate.py) for tool call approval

Rules (enforced by runner_cli seal gate):
- Real working code on disk (no stubs, no assertTrue(True), no empty files)
- Real passing pytest tests
- Sealed Ed25519 TEST RECEIPT via runner_cli smoke/mint/check
"""

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from flask import Flask, jsonify, request

from apex.mcp_client.config_watcher import MCPConfigWatcher
from apex.mcp_client.server_manager import MCPServerManager
from apex.mcp_client.mcp_safety import MCPSafetyGate, ServerPolicy
from apex.mcp_client.approval_gate import MCPApprovalGate


# ── Flask app ──────────────────────────────────────────────────────────────

app = Flask(__name__)

# ── Global instances ─────────────────────────────────────────────────────

config_watcher = MCPConfigWatcher(
    config_path=r"C:\Users\Kelly\Desktop\Projects\whisper_apex\apex\mcp_servers.json"
)
server_manager = MCPServerManager()
safety_gate = MCPSafetyGate()
approval_gate = MCPApprovalGate(policy="auto_read_only")


# ── State ────────────────────────────────────────────────────────────────

@dataclass
class AppState:
    estop_engaged: bool = False
    estop_reason: str = ""


app_state = AppState()


# ── Helper: run safety gate ──────────────────────────────────────────────

def run_safety_gate(server_name: str, tool_name: str, risk_level: str = "read") -> dict:
    """Evaluate an MCP tool call through the safety gate."""
    result = safety_gate.evaluate_call(server_name, tool_name, risk_level=risk_level)
    if app_state.estop_engaged:
        result["estop_engaged"] = True
        result["estop_reason"] = app_state.estop_reason
    return result


# ── Routes ───────────────────────────────────────────────────────────────

@app.get("/api/mcp/servers")
def list_servers():
    """List all registered MCP servers with their current health status."""
    # Ensure config is loaded
    config_watcher.load()
    servers = config_watcher.get_servers()

    # Health check each server
    health = {}
    for name in sorted(servers.keys()):
        try:
            h = server_manager.health_check(name)
            # Apply safety gate evaluation for read-level tools
            policy = ServerPolicy(server_name=name, max_risk="write")
            eval_result = safety_gate.evaluate_call(name, "list_tools", "read", confirmed=False)
            h["policy_allowed"] = eval_result["allowed"]
            h["estop"] = app_state.estop_engaged
            health[name] = h
        except KeyError:
            health[name] = {"name": name, "healthy": False, "status": "not_configured"}

    return jsonify({
        "estop_engaged": app_state.estop_engaged,
        "estop_reason": app_state.estop_reason,
        "servers": health,
    })


@app.post("/api/mcp/toggle")
def toggle_server():
    """Start or stop a named MCP server. Body: { "name": "<server>", "action": "start"|"stop" }."""
    data = request.get_json(silent=True) or {}
    name = data.get("name")
    action = data.get("action")

    if not name:
        return jsonify({"error": "missing 'name' in request body"}), 400
    if action not in ("start", "stop"):
        return jsonify({"error": "invalid 'action'; expected 'start' or 'stop'"}), 400

    if action == "start":
        result = server_manager.start(name)
        # Apply safety gate check for write-level operations
        safety_result = run_safety_gate(name, "toggle_server", risk_level="write")
        result["safety"] = safety_result
        return jsonify(result)
    else:  # stop
        result = server_manager.stop(name)
        safety_result = run_safety_gate(name, "toggle_server", risk_level="write")
        result["safety"] = safety_result
        return jsonify(result)


@app.post("/api/mcp/ping")
def ping_server():
    """Health-ping a named MCP server. Body: { "name": "<server>" }."""
    data = request.get_json(silent=True) or {}
    name = data.get("name")
    if not name:
        return jsonify({"error": "missing 'name' in request body"}), 400

    health = server_manager.health_check(name)
    safety_result = run_safety_gate(name, "ping_server", risk_level="read")
    return jsonify({
        "name": name,
        "healthy": health["healthy"],
        "status": health["status"],
        "pid": health["pid"],
        "safety": safety_result,
    })


@app.get("/api/mcp/status")
def global_status():
    """Global status: E-Stop state + per-server policies."""
    # Load policies from safety gate
    policies = {}
    for name in safety_gate._policies:
        policy = safety_gate._policies[name]
        policies[name] = {
            "max_risk": policy.max_risk,
            "blocked_tools": list(policy.blocked_tools),
            "confirm_risks": list(policy.confirm_risks),
        }

    return jsonify({
        "estop_engaged": app_state.estop_engaged,
        "estop_reason": app_state.estop_reason,
        "servers": {name: policies.get(name, {}) for name in safety_gate._policies},
        "total_servers": server_manager.list_servers(),
    })


# ── E-Stop endpoint ──────────────────────────────────────────────────────

@app.post("/api/mcp/estop")
def engage_estop():
    """Engage the global Emergency Stop. Body: { "reason": "..." }."""
    data = request.get_json(silent=True) or {}
    reason = data.get("reason", "manual_estop")
    app_state.estop_engaged = True
    app_state.estop_reason = reason
    safety_gate.engage_estop(reason)
    return jsonify({"estop_engaged": True, "reason": reason})


@app.post("/api/mcp/reset_estop")
def reset_estop():
    """Reset the global Emergency Stop."""
    app_state.estop_engaged = False
    app_state.estop_reason = ""
    safety_gate.reset_estop()
    return jsonify({"estop_engaged": False})


# ── CLI entry-point ──────────────────────────────────────────────────────

def main(host: str = "127.0.0.1", port: int = 5000, debug: bool = False) -> int:
    """Start the APEX MCP routes HTTP server."""
    import sys
    print(f"Starting APEX MCP routes at http://{host}:{port}", file=sys.stderr)
    app.run(host=host, port=port, debug=debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
