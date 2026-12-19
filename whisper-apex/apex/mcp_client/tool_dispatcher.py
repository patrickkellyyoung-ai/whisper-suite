"""MCP tools/call dispatcher with structured error and timeout handling.

Builds JSON-RPC 2.0 ``tools/call`` requests, sends them through a pluggable
transport, and turns every outcome into a ``ToolCallResult``. Failures never
leak as bare exceptions or silent ``None``; each one carries a ``kind``:

    unknown_tool        name not in the configured tool set (no request sent)
    invalid_arguments   name empty or arguments not a JSON object (no request sent)
    timeout             transport did not answer within the timeout
    transport_error     transport raised something other than a timeout
    protocol_error      response is not a valid JSON-RPC reply for this request
    rpc_error           server returned a JSON-RPC ``error`` object
    tool_error          server ran the tool and reported ``isError: true``

Transport contract: ``transport.request(payload: dict, timeout: float) -> dict``
returns the decoded JSON-RPC response, or raises ``TimeoutError``.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

ERROR_KINDS = (
    "unknown_tool",
    "invalid_arguments",
    "timeout",
    "transport_error",
    "protocol_error",
    "rpc_error",
    "tool_error",
)


class MCPCallError(Exception):
    """Raised by ``ToolCallResult.raise_for_error`` for a failed call."""

    def __init__(self, kind: str, tool: str, message: str, code: Optional[int] = None):
        super().__init__(f"[{kind}] {tool}: {message}")
        self.kind = kind
        self.tool = tool
        self.message = message
        self.code = code


@dataclass
class ToolCallResult:
    tool: str
    request_id: Optional[int]
    ok: bool
    kind: Optional[str] = None
    message: Optional[str] = None
    code: Optional[int] = None
    content: List[Dict[str, Any]] = field(default_factory=list)
    duration_s: float = 0.0

    @property
    def text(self) -> str:
        """Concatenated text of all ``type == "text"`` content items."""
        return "\n".join(
            str(item.get("text", "")) for item in self.content if item.get("type") == "text"
        )

    def raise_for_error(self) -> "ToolCallResult":
        if not self.ok:
            raise MCPCallError(self.kind or "transport_error", self.tool, self.message or "", self.code)
        return self


class ToolCallDispatcher:
    """Sends ``tools/call`` requests and normalises every outcome."""

    def __init__(
        self,
        transport: Any,
        known_tools: Optional[Iterable[str]] = None,
        default_timeout: float = 30.0,
    ) -> None:
        if default_timeout <= 0:
            raise ValueError("default_timeout must be positive")
        self._transport = transport
        self._known = set(known_tools) if known_tools is not None else None
        self._default_timeout = float(default_timeout)
        self._lock = threading.Lock()
        self._next_id = 1

    def _allocate_id(self) -> int:
        with self._lock:
            rid = self._next_id
            self._next_id += 1
            return rid

    def dispatch(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> ToolCallResult:
        if not isinstance(name, str) or not name.strip():
            return ToolCallResult(
                tool=str(name), request_id=None, ok=False, kind="invalid_arguments",
                message="tool name must be a non-empty string",
            )
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return ToolCallResult(
                tool=name, request_id=None, ok=False, kind="invalid_arguments",
                message="arguments must be a JSON object",
            )
        if self._known is not None and name not in self._known:
            return ToolCallResult(
                tool=name, request_id=None, ok=False, kind="unknown_tool",
                message=f"tool {name!r} is not registered",
            )
        effective_timeout = self._default_timeout if timeout is None else float(timeout)
        if effective_timeout <= 0:
            return ToolCallResult(
                tool=name, request_id=None, ok=False, kind="invalid_arguments",
                message="timeout must be positive",
            )

        rid = self._allocate_id()
        payload = {
            "jsonrpc": "2.0",
            "id": rid,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
        try:
            response = self._transport.request(payload, effective_timeout)
        except TimeoutError:
            return ToolCallResult(
                tool=name, request_id=rid, ok=False, kind="timeout",
                message=f"no response within {effective_timeout:g}s",
            )
        except Exception as exc:  # transport failure of any other kind
            return ToolCallResult(
                tool=name, request_id=rid, ok=False, kind="transport_error",
                message=f"{type(exc).__name__}: {exc}",
            )

        return self._interpret(name, rid, response)

    @staticmethod
    def _interpret(name: str, rid: int, response: Any) -> ToolCallResult:
        if not isinstance(response, dict) or response.get("jsonrpc") != "2.0":
            return ToolCallResult(
                tool=name, request_id=rid, ok=False, kind="protocol_error",
                message="response is not a JSON-RPC 2.0 object",
            )
        if response.get("id") != rid:
            return ToolCallResult(
                tool=name, request_id=rid, ok=False, kind="protocol_error",
                message=f"response id {response.get('id')!r} does not match request id {rid}",
            )
        if "error" in response:
            err = response["error"]
            if not isinstance(err, dict):
                return ToolCallResult(
                    tool=name, request_id=rid, ok=False, kind="protocol_error",
                    message="malformed error object",
                )
            code = err.get("code")
            return ToolCallResult(
                tool=name, request_id=rid, ok=False, kind="rpc_error",
                code=code if isinstance(code, int) else None,
                message=str(err.get("message", "unknown RPC error")),
            )
        result = response.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("content"), list):
            return ToolCallResult(
                tool=name, request_id=rid, ok=False, kind="protocol_error",
                message="result must be an object with a 'content' list",
            )
        content = [item for item in result["content"] if isinstance(item, dict)]
        if result.get("isError") is True:
            text = "\n".join(str(i.get("text", "")) for i in content if i.get("type") == "text")
            return ToolCallResult(
                tool=name, request_id=rid, ok=False, kind="tool_error",
                message=text or "tool reported an error", content=content,
            )
        return ToolCallResult(tool=name, request_id=rid, ok=True, content=content)


def main() -> int:
    class _Echo:
        def request(self, payload, timeout):
            args = payload["params"]["arguments"]
            return {
                "jsonrpc": "2.0",
                "id": payload["id"],
                "result": {"content": [{"type": "text", "text": json.dumps(args, sort_keys=True)}]},
            }

    d = ToolCallDispatcher(_Echo(), known_tools=["echo"])
    res = d.dispatch("echo", {"x": 1})
    assert res.ok and json.loads(res.text) == {"x": 1}
    print("tool_dispatcher self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
