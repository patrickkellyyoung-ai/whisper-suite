from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class MCPToolCall:
    id: str
    server: str
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MCPToolResult:
    call_id: str
    server: str
    name: str
    ok: bool
    output: Any = None
    error: Optional[str] = None


class AgentMCPLoop:
    """MCP tool-loop integration for APEX Live Chat & Autonomous Runner."""

    def __init__(self, max_rounds: int = 8):
        self.max_rounds = max(1, int(max_rounds))
        self._tools: Dict[str, Callable[[Dict[str, Any]], Any]] = {}
        self._schemas: List[Dict[str, Any]] = []

    def register_tool(
        self,
        server: str,
        name: str,
        handler: Callable[[Dict[str, Any]], Any],
        description: str = "",
    ) -> None:
        if not server or not name or not callable(handler):
            raise ValueError("server, name, and callable handler are required")
        key = f"{server}.{name}"
        self._tools[key] = handler
        self._schemas.append({"server": server, "name": name, "key": key, "description": description})

    def list_tools(self) -> List[Dict[str, Any]]:
        return list(self._schemas)

    def execute_call(self, call: MCPToolCall) -> MCPToolResult:
        key = f"{call.server}.{call.name}"
        handler = self._tools.get(key)
        if not handler:
            return MCPToolResult(
                call_id=call.id,
                server=call.server,
                name=call.name,
                ok=False,
                error=f"Unknown MCP tool: {key}",
            )
        try:
            out = handler(call.arguments)
            return MCPToolResult(
                call_id=call.id,
                server=call.server,
                name=call.name,
                ok=True,
                output=out,
            )
        except Exception as exc:
            return MCPToolResult(
                call_id=call.id,
                server=call.server,
                name=call.name,
                ok=False,
                error=str(exc),
            )

    def run_turn(
        self,
        messages: List[Dict[str, Any]],
        model_fn: Callable[[List[Dict[str, Any]], List[Dict[str, Any]]], Dict[str, Any]],
        max_rounds: Optional[int] = None,
    ) -> Dict[str, Any]:
        limit = max_rounds if max_rounds is not None else self.max_rounds
        convo = [dict(m) for m in messages]
        tool_history: List[MCPToolResult] = []
        rounds = 0
        final_content = ""

        while rounds < limit:
            rounds += 1
            response = model_fn(convo, self._schemas)
            final_content = response.get("content", "")
            raw_calls = response.get("tool_calls") or []
            if not raw_calls:
                convo.append({"role": "assistant", "content": final_content})
                break

            convo.append({"role": "assistant", "content": final_content, "tool_calls": raw_calls})
            for idx, rc in enumerate(raw_calls):
                call = MCPToolCall(
                    id=rc.get("id", f"call_{rounds}_{idx}"),
                    server=rc["server"],
                    name=rc["name"],
                    arguments=rc.get("arguments") or {},
                )
                res = self.execute_call(call)
                tool_history.append(res)
                convo.append({
                    "role": "tool",
                    "tool_call_id": res.call_id,
                    "name": f"{res.server}.{res.name}",
                    "content": str(res.output if res.ok else f"ERROR: {res.error}"),
                })

        return {
            "final_content": final_content,
            "rounds": rounds,
            "tool_history": tool_history,
            "messages": convo,
        }


def main() -> None:
    loop = AgentMCPLoop(max_rounds=5)
    loop.register_tool("fs", "read_note", lambda args: f"note:{args.get('id', '0')}", "Read a workspace note")
    loop.register_tool("math", "add", lambda args: args["a"] + args["b"], "Add two numbers")

    step = {"n": 0}

    def mock_model(msgs: List[Dict[str, Any]], schemas: List[Dict[str, Any]]) -> Dict[str, Any]:
        step["n"] += 1
        if step["n"] == 1:
            return {
                "content": "",
                "tool_calls": [
                    {"id": "c1", "server": "math", "name": "add", "arguments": {"a": 19, "b": 23}},
                    {"id": "c2", "server": "fs", "name": "missing", "arguments": {}},
                ],
            }
        return {"content": f"Computed result from {len(msgs)} messages.", "tool_calls": []}

    out = loop.run_turn([{"role": "user", "content": "Add 19 and 23"}], mock_model)
    assert out["rounds"] == 2
    assert len(out["tool_history"]) == 2
    assert out["tool_history"][0].ok is True and out["tool_history"][0].output == 42
    assert out["tool_history"][1].ok is False
    print(f"APEX2-053-R2_MCP_LOOP_PASS rounds={out['rounds']} tools={len(out['tool_history'])}")


if __name__ == "__main__":
    main()
