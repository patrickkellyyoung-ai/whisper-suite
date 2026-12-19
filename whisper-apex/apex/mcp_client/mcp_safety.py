"""Per-MCP-server risk policy & Emergency Stop latch integration for Whisper APEX v2.0 Studio."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Optional

RISK_ORDER: Dict[str, int] = {
    "read": 1,
    "write": 2,
    "admin": 3,
    "blocked": 99,
}


@dataclass(frozen=True)
class ServerPolicy:
    server_name: str
    max_risk: str = "write"
    blocked_tools: FrozenSet[str] = field(default_factory=frozenset)
    confirm_risks: FrozenSet[str] = field(default_factory=lambda: frozenset({"admin"}))


class MCPSafetyGate:
    """Enforces per-server risk policies and a global Emergency Stop (E-Stop) latch."""

    def __init__(self) -> None:
        self._estop_engaged: bool = False
        self._estop_reason: Optional[str] = None
        self._policies: Dict[str, ServerPolicy] = {}

    def engage_estop(self, reason: str = "manual_estop") -> None:
        self._estop_engaged = True
        self._estop_reason = reason

    def reset_estop(self) -> None:
        self._estop_engaged = False
        self._estop_reason = None

    def is_estop_engaged(self) -> bool:
        return self._estop_engaged

    def set_policy(self, policy: ServerPolicy) -> None:
        if policy.max_risk not in RISK_ORDER:
            raise ValueError(f"Invalid max_risk {policy.max_risk!r}")
        self._policies[policy.server_name] = policy

    def evaluate_call(
        self,
        server_name: str,
        tool_name: str,
        risk_level: str = "read",
        confirmed: bool = False,
    ) -> Dict[str, Any]:
        if risk_level not in RISK_ORDER:
            return {"allowed": False, "reason": f"unknown_risk_level:{risk_level}", "requires_confirmation": False}

        if self._estop_engaged:
            return {
                "allowed": False,
                "reason": f"estop_engaged:{self._estop_reason}",
                "requires_confirmation": False,
            }

        policy = self._policies.get(server_name, ServerPolicy(server_name=server_name))
        if tool_name in policy.blocked_tools:
            return {"allowed": False, "reason": "tool_blocked_by_policy", "requires_confirmation": False}

        if RISK_ORDER[risk_level] > RISK_ORDER[policy.max_risk]:
            return {
                "allowed": False,
                "reason": f"risk_exceeds_policy:{risk_level}>{policy.max_risk}",
                "requires_confirmation": False,
            }

        if risk_level in policy.confirm_risks and not confirmed:
            return {
                "allowed": False,
                "reason": "confirmation_required",
                "requires_confirmation": True,
            }

        return {"allowed": True, "reason": "ok", "requires_confirmation": False}


def main() -> int:
    gate = MCPSafetyGate()
    gate.set_policy(
        ServerPolicy(
            server_name="filesystem",
            max_risk="admin",
            blocked_tools=frozenset({"format_disk"}),
            confirm_risks=frozenset({"admin"}),
        )
    )

    assert gate.evaluate_call("filesystem", "read_file", "read")["allowed"] is True
    assert gate.evaluate_call("filesystem", "format_disk", "read")["allowed"] is False

    need_conf = gate.evaluate_call("filesystem", "delete_dir", "admin", confirmed=False)
    assert need_conf["allowed"] is False and need_conf["requires_confirmation"] is True
    assert gate.evaluate_call("filesystem", "delete_dir", "admin", confirmed=True)["allowed"] is True

    gate.engage_estop("runaway_loop")
    assert gate.evaluate_call("filesystem", "read_file", "read")["allowed"] is False
    gate.reset_estop()
    assert gate.evaluate_call("filesystem", "read_file", "read")["allowed"] is True

    print("PASS: APEX2-040-R2 mcp_safety verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
