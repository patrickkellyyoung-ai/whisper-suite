import html
import time
from collections import deque
from dataclasses import dataclass, field


@dataclass
class MCPServerState:
    name: str
    transport: str = "stdio"
    status: str = "connected"  # connected | disconnected | error
    tools: list[str] = field(default_factory=list)
    last_ping_ms: float = 0.0


class MCPInspectorPanel:
    """MCP live inspector panel state & HTML renderer for Whisper APEX v2.0 Studio."""

    def __init__(self, max_logs: int = 200):
        self.servers: dict[str, MCPServerState] = {}
        self.logs: deque[dict] = deque(maxlen=max_logs)
        self.filter_server: str | None = None
        self.filter_text: str = ""

    def register_server(
        self,
        name: str,
        transport: str = "stdio",
        status: str = "connected",
        tools: list[str] | None = None,
        last_ping_ms: float = 1.0,
    ) -> MCPServerState:
        srv = MCPServerState(
            name=name,
            transport=transport,
            status=status,
            tools=list(tools or []),
            last_ping_ms=last_ping_ms,
        )
        self.servers[name] = srv
        return srv

    def set_server_status(self, name: str, status: str) -> None:
        if name not in self.servers:
            raise KeyError(f"Unknown MCP server: {name}")
        self.servers[name].status = status

    def record_call(
        self,
        server: str,
        tool: str,
        duration_ms: float,
        ok: bool = True,
        summary: str = "",
        timestamp: float | None = None,
    ) -> dict:
        entry = {
            "timestamp": float(timestamp if timestamp is not None else time.time()),
            "server": server,
            "tool": tool,
            "duration_ms": round(float(duration_ms), 2),
            "ok": bool(ok),
            "summary": summary,
        }
        self.logs.appendleft(entry)
        return entry

    def set_filter(self, server: str | None = None, text: str = "") -> None:
        self.filter_server = server
        self.filter_text = text.lower().strip()

    def get_snapshot(self) -> dict:
        filtered_logs = [
            log
            for log in self.logs
            if (self.filter_server is None or log["server"] == self.filter_server)
            and (
                not self.filter_text
                or self.filter_text in log["tool"].lower()
                or self.filter_text in log["summary"].lower()
            )
        ]
        return {
            "servers": [
                {
                    "name": s.name,
                    "transport": s.transport,
                    "status": s.status,
                    "tool_count": len(s.tools),
                    "tools": s.tools,
                    "last_ping_ms": s.last_ping_ms,
                }
                for s in self.servers.values()
            ],
            "logs": filtered_logs,
        }

    def render_html(self) -> str:
        snap = self.get_snapshot()
        srv_rows = "".join(
            f"<tr><td>{html.escape(s['name'])}</td><td>{html.escape(s['transport'])}</td>"
            f"<td>{html.escape(s['status'])}</td><td>{s['tool_count']}</td></tr>"
            for s in snap["servers"]
        )
        log_rows = "".join(
            f"<li class=\"{'ok' if l['ok'] else 'err'}\">"
            f"[{html.escape(l['server'])}] {html.escape(l['tool'])} "
            f"({l['duration_ms']}ms) - {html.escape(l['summary'])}</li>"
            for l in snap["logs"]
        )
        return (
            "<div class='mcp-inspector'>"
            f"<table><thead><tr><th>Server</th><th>Transport</th><th>Status</th><th>Tools</th></tr></thead>"
            f"<tbody>{srv_rows}</tbody></table>"
            f"<ul class='mcp-logs'>{log_rows}</ul>"
            "</div>"
        )
