"""Per-persona MCP server allowlist (restrict which persona sees what) for Whisper APEX v2.0 Studio."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Set


class PersonaMCPACL:
    """Enforces per-persona MCP server and tool visibility allowlists (default-deny)."""

    def __init__(self) -> None:
        self._server_acl: Dict[str, Set[str]] = {}
        self._tool_acl: Dict[str, Dict[str, Set[str]]] = {}

    def set_allowlist(
        self,
        persona_id: str,
        allowed_servers: Iterable[str],
        tool_overrides: Optional[Dict[str, Iterable[str]]] = None,
    ) -> None:
        if not persona_id:
            raise ValueError("persona_id must be non-empty")
        self._server_acl[persona_id] = set(allowed_servers)
        if tool_overrides:
            self._tool_acl[persona_id] = {
                srv: set(tools) for srv, tools in tool_overrides.items()
            }
        else:
            self._tool_acl.pop(persona_id, None)

    def is_server_allowed(self, persona_id: str, server_name: str) -> bool:
        return server_name in self._server_acl.get(persona_id, set())

    def is_tool_allowed(self, persona_id: str, server_name: str, tool_name: str) -> bool:
        if not self.is_server_allowed(persona_id, server_name):
            return False
        overrides = self._tool_acl.get(persona_id, {})
        if server_name in overrides:
            return tool_name in overrides[server_name]
        return True

    def filter_tools_for_persona(
        self,
        persona_id: str,
        server_tools: Dict[str, List[Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        visible: List[Dict[str, Any]] = []
        for server_name, tools in server_tools.items():
            if not self.is_server_allowed(persona_id, server_name):
                continue
            for tool in tools:
                tname = str(tool.get("name", ""))
                if self.is_tool_allowed(persona_id, server_name, tname):
                    visible.append({"server": server_name, **tool})
        return visible


def main() -> int:
    acl = PersonaMCPACL()
    acl.set_allowlist(
        "arch",
        allowed_servers=("docs", "git"),
        tool_overrides={"git": ("status", "log")},
    )
    acl.set_allowlist("ux", allowed_servers=("docs",))

    catalog = {
        "docs": [{"name": "search_docs"}],
        "git": [{"name": "status"}, {"name": "log"}, {"name": "push"}],
        "admin": [{"name": "drop_db"}],
    }

    arch_tools = acl.filter_tools_for_persona("arch", catalog)
    assert {(t["server"], t["name"]) for t in arch_tools} == {
        ("docs", "search_docs"),
        ("git", "status"),
        ("git", "log"),
    }

    ux_tools = acl.filter_tools_for_persona("ux", catalog)
    assert {(t["server"], t["name"]) for t in ux_tools} == {("docs", "search_docs")}

    # Unlisted persona sees nothing (default-deny)
    assert acl.filter_tools_for_persona("guest", catalog) == []

    print("PASS: APEX2-054-R2 persona_mcp_acl verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
