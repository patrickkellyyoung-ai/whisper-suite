"""WHISP-370: AI tool-call permission & human-approval hook (`on_tool_call`)."""

from __future__ import annotations

from typing import Any, Callable, Dict, Set


class ToolPermissionDenied(PermissionError):
    """Raised when an AI tool call is denied by policy or human-approval hook."""


class ToolApprovalGuard:
    """Enforces allowlists and optional human-approval callbacks before tool execution."""

    def __init__(
        self,
        auto_allow: Set[str] | None = None,
        on_tool_call: Callable[[str, Dict[str, Any]], bool] | None = None,
    ) -> None:
        self.auto_allow: Set[str] = set(auto_allow or set())
        self.on_tool_call = on_tool_call

    def authorize(self, tool_name: str, args: Dict[str, Any]) -> None:
        if tool_name in self.auto_allow:
            return
        if self.on_tool_call is not None and self.on_tool_call(tool_name, args):
            return
        raise ToolPermissionDenied(f"Tool call '{tool_name}' denied")
