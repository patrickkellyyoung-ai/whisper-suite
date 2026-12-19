"""Pillar 2 integration smoke: APEX calling live mock MCP tools end-to-end (APEX2-065-R2).

Wires the Pillar 2 pieces together in one process:

  * two in-process mock MCP servers ("notes" and "files"), each speaking JSON-RPC
    ``tools/call`` and emitting ``notifications/progress`` while it works,
  * ``NamespaceResolver`` exposing both servers' tools under collision-safe names,
  * ``ToolCallDispatcher`` as the single entry point APEX uses,
  * ``NotificationHandler`` receiving the progress and log stream.

``run_smoke()`` performs real calls through that stack and returns a report.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.mcp_client.mcp_notifications import NotificationHandler  # noqa: E402
from apex.mcp_client.namespace_resolver import NamespaceResolver  # noqa: E402
from apex.mcp_client.tool_dispatcher import ToolCallDispatcher  # noqa: E402

ToolFn = Callable[[Dict[str, Any], Callable[[float, float, str], None]], str]


class MockMCPServer:
    """A live JSON-RPC MCP server living in-process."""

    def __init__(self, name: str, tools: Dict[str, ToolFn]) -> None:
        self.name = name
        self._tools = tools
        self.notifications_sent: List[Dict[str, Any]] = []
        self.handler: NotificationHandler | None = None

    def tool_names(self) -> List[str]:
        return sorted(self._tools)

    def _progress(self, token: str) -> Callable[[float, float, str], None]:
        def emit(progress: float, total: float, message: str) -> None:
            note = {
                "jsonrpc": "2.0",
                "method": "notifications/progress",
                "params": {"progressToken": token, "progress": progress,
                           "total": total, "message": message},
            }
            self.notifications_sent.append(note)
            if self.handler is not None:
                self.handler.handle(note)
        return emit

    def handle(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        rid = payload["id"]
        params = payload.get("params", {})
        name = params.get("name")
        args = params.get("arguments", {})
        if name not in self._tools:
            return {"jsonrpc": "2.0", "id": rid,
                    "error": {"code": -32601, "message": f"unknown tool {name!r} on {self.name}"}}
        try:
            text = self._tools[name](args, self._progress(f"{self.name}:{rid}"))
        except Exception as exc:  # the tool ran and failed: report as isError
            return {"jsonrpc": "2.0", "id": rid,
                    "result": {"isError": True,
                               "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}]}}
        return {"jsonrpc": "2.0", "id": rid,
                "result": {"isError": False, "content": [{"type": "text", "text": text}]}}


class RoutingTransport:
    """Routes exposed tool names to the right server via the resolver."""

    def __init__(self, resolver: NamespaceResolver, servers: Dict[str, MockMCPServer]) -> None:
        self._resolver = resolver
        self._servers = servers

    def request(self, payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
        exposed = payload["params"]["name"]
        server_id, tool = self._resolver.resolve(exposed)
        forwarded = {**payload, "params": {**payload["params"], "name": tool}}
        return self._servers[server_id].handle(forwarded)


def _notes_tools() -> Dict[str, ToolFn]:
    def search(args, progress):
        query = str(args.get("query", "")).lower()
        notes = {"alpha": "meeting moved to noon", "beta": "buy coffee", "gamma": "noon standup"}
        hits = []
        items = list(notes.items())
        for i, (key, body) in enumerate(items, 1):
            progress(i, len(items), f"scanning {key}")
            if query and query in body:
                hits.append(key)
        if not hits:
            raise LookupError(f"no notes match {query!r}")
        return ",".join(hits)

    def read(args, progress):
        return {"alpha": "meeting moved to noon"}[args["id"]]

    return {"search": search, "read": read}


def _files_tools() -> Dict[str, ToolFn]:
    def search(args, progress):
        pattern = str(args.get("pattern", ""))
        files = ["report.txt", "todo.md", "noon-plan.txt"]
        progress(1, 1, "listing")
        return ",".join(f for f in files if pattern in f)

    def read(args, progress):
        raise PermissionError(f"{args.get('path')} is read-protected")

    return {"search": search, "read": read}


def build_stack():
    notes = MockMCPServer("notes", _notes_tools())
    files = MockMCPServer("files", _files_tools())
    resolver = NamespaceResolver()
    resolver.register_server("notes", notes.tool_names())
    resolver.register_server("files", files.tool_names())
    servers = {"notes": notes, "files": files}
    handler = NotificationHandler(min_level="debug")
    for s in servers.values():
        s.handler = handler
    dispatcher = ToolCallDispatcher(
        RoutingTransport(resolver, servers),
        known_tools=[t.exposed_name for t in resolver.exposed_tools()],
        default_timeout=5.0,
    )
    return dispatcher, resolver, servers, handler


def run_smoke() -> Dict[str, Any]:
    dispatcher, resolver, servers, handler = build_stack()
    progress_seen: List[Any] = []
    handler.on_progress(progress_seen.append)

    report: Dict[str, Any] = {}
    report["collisions"] = sorted(t.exposed_name for t in resolver.exposed_tools() if t.collides)
    report["notes_search"] = dispatcher.dispatch("notes__search", {"query": "noon"})
    report["files_search"] = dispatcher.dispatch("files__search", {"pattern": "noon"})
    report["notes_read"] = dispatcher.dispatch("notes__read", {"id": "alpha"})
    report["files_read"] = dispatcher.dispatch("files__read", {"path": "secret.txt"})
    report["missing"] = dispatcher.dispatch("notes__search", {"query": "zzz"})
    report["unknown"] = dispatcher.dispatch("nope__search", {})
    report["progress_events"] = len(progress_seen)
    per_token: Dict[str, List[float]] = {}
    for ev in progress_seen:
        per_token.setdefault(repr(ev.token), []).append(ev.progress)
    report["progress_fractions_monotonic"] = all(
        all(a <= b for a, b in zip(seq, seq[1:])) for seq in per_token.values()
    )
    return report


def main() -> int:
    r = run_smoke()
    assert r["notes_search"].ok and r["notes_search"].text == "alpha,gamma", r["notes_search"]
    assert r["files_search"].ok and r["files_search"].text == "noon-plan.txt"
    assert r["notes_read"].text == "meeting moved to noon"
    assert r["files_read"].kind == "tool_error" and "read-protected" in r["files_read"].message
    assert r["missing"].kind == "tool_error"
    assert r["unknown"].kind == "unknown_tool"
    assert r["collisions"] == ["files__read", "files__search", "notes__read", "notes__search"], r["collisions"]
    assert r["progress_events"] > 0 and r["progress_fractions_monotonic"]
    print("pillar2 smoke self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
