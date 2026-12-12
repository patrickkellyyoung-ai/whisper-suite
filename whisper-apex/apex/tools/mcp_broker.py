"""Per-agent MCP server/tool/resource authorization broker (APEX-048)."""
from __future__ import annotations

import fnmatch
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ToolResult  # noqa: E402


@dataclass(frozen=True)
class PermissionRule:
    """A scoped rule. `deny` rules always take precedence over `allow` rules."""
    effect: str
    agent: str = "*"
    server: str = "*"
    tool: str = "*"
    resource: str = "*"

    def __post_init__(self):
        effect = self.effect.strip().lower()
        if effect not in {"allow", "deny"}:
            raise ValueError("effect must be 'allow' or 'deny'")
        object.__setattr__(self, "effect", effect)


@dataclass(frozen=True)
class Authorization:
    allowed: bool
    reason: str
    matched_rule: PermissionRule | None = None


class McpPermissionBroker:
    """Apply deny-first scoped rules before forwarding MCP tool calls.

    Matching is case-insensitive glob matching (`*` is the default wildcard).
    Calls with no matching allow rule are denied. For structured arguments,
    resource scope is derived from values under `uri`, `resource`, or `path`
    keys (recursively); absent resource fields match the wildcard resource.
    """

    RESOURCE_KEYS = frozenset({"uri", "resource", "path"})

    def __init__(self, rules: Iterable[PermissionRule] = ()):
        self._rules = tuple(rules)

    @property
    def rules(self) -> tuple[PermissionRule, ...]:
        return self._rules

    @staticmethod
    def _matches(pattern: str, value: str) -> bool:
        return fnmatch.fnmatchcase(str(value).casefold(), str(pattern).casefold())

    @classmethod
    def _resources(cls, value: Any, parent_key: str = "") -> list[str]:
        found: list[str] = []
        if isinstance(value, dict):
            for key, child in value.items():
                if str(key).casefold() in cls.RESOURCE_KEYS and isinstance(child, (str, int)):
                    found.append(str(child))
                else:
                    found.extend(cls._resources(child, str(key)))
        elif isinstance(value, list):
            for child in value:
                found.extend(cls._resources(child, parent_key))
        return found

    @staticmethod
    def _rule_matches(rule: PermissionRule, agent: str, server: str,
                      tool: str, resource: str) -> bool:
        return (McpPermissionBroker._matches(rule.agent, agent)
                and McpPermissionBroker._matches(rule.server, server)
                and McpPermissionBroker._matches(rule.tool, tool)
                and McpPermissionBroker._matches(rule.resource, resource))

    def authorize(self, agent: str, server: str, tool: str,
                  arguments: dict[str, Any] | None = None) -> Authorization:
        if not all(str(value or "").strip() for value in (agent, server, tool)):
            return Authorization(False, "agent, server, and tool are required")
        resources = self._resources(arguments or {}) or ["*"]
        matching_by_resource = {
            resource: [rule for rule in self._rules
                       if self._rule_matches(rule, agent, server, tool, resource)]
            for resource in resources
        }
        denied = next((rule for rules in matching_by_resource.values()
                       for rule in rules if rule.effect == "deny"), None)
        if denied:
            return Authorization(False, "matched explicit deny rule", denied)
        if matching_by_resource and all(any(rule.effect == "allow" for rule in rules)
                                        for rules in matching_by_resource.values()):
            allowed = next(rule for rules in matching_by_resource.values()
                           for rule in rules if rule.effect == "allow")
            return Authorization(True, "matched allow rule for every resource", allowed)
        return Authorization(False, "no matching allow rule")

    def call_tool(self, client: Any, *, agent: str, server: str, tool: str,
                  arguments: dict[str, Any] | None = None) -> ToolResult:
        """Authorize and forward one tool call, returning an APEX ToolResult."""
        args = dict(arguments or {})
        authorization = self.authorize(agent, server, tool, args)
        start = time.perf_counter()
        if not authorization.allowed:
            return ToolResult(tool_call_id="", name=tool, ok=False, output="",
                              error=authorization.reason,
                              duration_ms=(time.perf_counter() - start) * 1000,
                              metadata={"code": "MCP_PERMISSION_DENIED", "agent": agent,
                                        "server": server, "tool": tool,
                                        "resource": self._resources(args)})
        try:
            response = client.call_tool(tool, args)
            elapsed = (time.perf_counter() - start) * 1000
            if not isinstance(response, dict):
                raise TypeError("MCP call_tool response must be an object")
            content = response.get("content") or []
            output = "\n".join(
                str(item.get("text", "")) if isinstance(item, dict) else str(item)
                for item in content
            )
            is_error = bool(response.get("isError", False))
            return ToolResult(tool_call_id=str(response.get("_meta", {}).get("tool_call_id", "")),
                              name=tool, ok=not is_error, output=output,
                              error=output if is_error else None, duration_ms=elapsed,
                              metadata={"agent": agent, "server": server,
                                        "authorization": authorization.reason,
                                        "structured_content": response.get("structuredContent")})
        except Exception as exc:  # transport errors become data for the caller
            return ToolResult(tool_call_id="", name=tool, ok=False, output="",
                              error=f"{type(exc).__name__}: {exc}",
                              duration_ms=(time.perf_counter() - start) * 1000,
                              metadata={"code": "MCP_CALL_FAILED", "agent": agent,
                                        "server": server, "authorization": authorization.reason})


__all__ = ["PermissionRule", "Authorization", "McpPermissionBroker"]


def main() -> int:
    rules = [PermissionRule("allow", agent="opal", server="local-*",
                            tool="read_*", resource="workspace://notes/*")]
    broker = McpPermissionBroker(rules)
    allowed = broker.authorize("Opal", "local-notes", "read_file",
                               {"uri": "workspace://notes/today.md"})
    denied = broker.authorize("Mira", "local-notes", "read_file",
                              {"uri": "workspace://notes/today.md"})
    if not allowed.allowed or denied.allowed:
        raise RuntimeError("permission-broker smoke check failed")
    print("APEX-048_MCP_BROKER_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
