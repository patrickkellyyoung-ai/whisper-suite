"""MCP prompts/list and prompts/get template bridge for Whisper APEX.

Wraps any MCP server that advertises the `prompts` capability. It lists the
server's prompt templates, validates the arguments a caller supplies against
the declared argument list, calls prompts/get, and turns the returned
messages into plain role/text pairs that APEX can feed to a persona.

The bridge does not own a transport. The caller passes a `request` callable
that takes (method, params) and returns the JSON-RPC `result` value, or
raises PromptBridgeError. The stdio and HTTP transports in this package
satisfy that contract.
"""

from __future__ import annotations

import json
import re
import subprocess  # noqa: F401  (used by main)
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

PROMPT_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,128}$")

ERR_UNKNOWN_PROMPT = "unknown_prompt"
ERR_MISSING_ARG = "missing_argument"
ERR_BAD_ARG = "bad_argument"
ERR_PROTOCOL = "protocol_error"
ERR_NO_CAPABILITY = "no_prompts_capability"


class PromptBridgeError(Exception):
    """Raised for every failure in this module. `.code` is stable."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class PromptArgument:
    name: str
    description: str
    required: bool


@dataclass(frozen=True)
class PromptSpec:
    name: str
    description: str
    arguments: tuple = ()

    def argument_names(self) -> List[str]:
        return [a.name for a in self.arguments]


@dataclass(frozen=True)
class PromptMessage:
    role: str
    text: str


@dataclass
class RenderedPrompt:
    name: str
    description: str
    messages: List[PromptMessage] = field(default_factory=list)

    def as_chat(self) -> List[Dict[str, str]]:
        return [{"role": m.role, "content": m.text} for m in self.messages]


Request = Callable[[str, Dict[str, Any]], Any]


def _parse_args(raw: Any) -> tuple:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise PromptBridgeError(ERR_PROTOCOL, "prompt 'arguments' must be a list")
    out = []
    for item in raw:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"]:
            raise PromptBridgeError(ERR_PROTOCOL, "argument entry needs a non-empty string 'name'")
        out.append(
            PromptArgument(
                name=item["name"],
                description=str(item.get("description", "")),
                required=bool(item.get("required", False)),
            )
        )
    return tuple(out)


def _text_of(content: Any) -> str:
    """Flatten an MCP message content block into text.

    Text blocks are used as-is. Other block types (image, resource) are
    replaced with a short marker so the persona sees that something was there
    without the bridge inventing content for it.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        kind = content.get("type")
        if kind == "text" and isinstance(content.get("text"), str):
            return content["text"]
        if kind == "resource":
            res = content.get("resource") or {}
            if isinstance(res.get("text"), str):
                return res["text"]
            uri = res.get("uri", "unknown")
            return f"[resource: {uri}]"
        if kind in ("image", "audio"):
            return f"[{kind} content omitted]"
    raise PromptBridgeError(ERR_PROTOCOL, f"unsupported content block: {json.dumps(content)[:80]}")


class PromptBridge:
    """List, validate, and render MCP prompt templates through a transport."""

    def __init__(self, request: Request, server_capabilities: Optional[Dict[str, Any]] = None):
        self._request = request
        self._caps = server_capabilities
        self._cache: Optional[Dict[str, PromptSpec]] = None

    def _require_capability(self) -> None:
        if self._caps is not None and "prompts" not in self._caps:
            raise PromptBridgeError(ERR_NO_CAPABILITY, "server did not advertise prompts")

    def list_prompts(self, refresh: bool = False) -> List[PromptSpec]:
        self._require_capability()
        if self._cache is not None and not refresh:
            return list(self._cache.values())
        specs: Dict[str, PromptSpec] = {}
        cursor: Optional[str] = None
        seen_cursors = set()
        while True:
            params: Dict[str, Any] = {}
            if cursor is not None:
                params["cursor"] = cursor
            result = self._request("prompts/list", params)
            if not isinstance(result, dict) or not isinstance(result.get("prompts", []), list):
                raise PromptBridgeError(ERR_PROTOCOL, "prompts/list result has no 'prompts' list")
            for item in result.get("prompts", []):
                if not isinstance(item, dict) or not isinstance(item.get("name"), str):
                    raise PromptBridgeError(ERR_PROTOCOL, "prompt entry has no string 'name'")
                name = item["name"]
                if not PROMPT_NAME_RE.match(name):
                    raise PromptBridgeError(ERR_PROTOCOL, f"illegal prompt name: {name!r}")
                if name in specs:
                    raise PromptBridgeError(ERR_PROTOCOL, f"duplicate prompt name: {name}")
                specs[name] = PromptSpec(
                    name=name,
                    description=str(item.get("description", "")),
                    arguments=_parse_args(item.get("arguments")),
                )
            cursor = result.get("nextCursor")
            if not cursor:
                break
            if cursor in seen_cursors:
                raise PromptBridgeError(ERR_PROTOCOL, "pagination cursor repeated")
            seen_cursors.add(cursor)
        self._cache = specs
        return list(specs.values())

    def get_spec(self, name: str) -> PromptSpec:
        for spec in self.list_prompts():
            if spec.name == name:
                return spec
        raise PromptBridgeError(ERR_UNKNOWN_PROMPT, f"no prompt named {name!r}")

    def render(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> RenderedPrompt:
        spec = self.get_spec(name)
        args = dict(arguments or {})
        declared = {a.name: a for a in spec.arguments}
        for key, value in args.items():
            if key not in declared:
                raise PromptBridgeError(ERR_BAD_ARG, f"{name} has no argument {key!r}")
            if not isinstance(value, str):
                raise PromptBridgeError(ERR_BAD_ARG, f"argument {key!r} must be a string")
        for arg in spec.arguments:
            if arg.required and arg.name not in args:
                raise PromptBridgeError(ERR_MISSING_ARG, f"{name} requires argument {arg.name!r}")
        result = self._request("prompts/get", {"name": name, "arguments": args})
        if not isinstance(result, dict) or not isinstance(result.get("messages"), list):
            raise PromptBridgeError(ERR_PROTOCOL, "prompts/get result has no 'messages' list")
        messages = []
        for msg in result["messages"]:
            if not isinstance(msg, dict) or msg.get("role") not in ("user", "assistant"):
                raise PromptBridgeError(ERR_PROTOCOL, "message role must be 'user' or 'assistant'")
            messages.append(PromptMessage(role=msg["role"], text=_text_of(msg.get("content"))))
        if not messages:
            raise PromptBridgeError(ERR_PROTOCOL, f"prompt {name!r} rendered zero messages")
        return RenderedPrompt(
            name=name,
            description=str(result.get("description", spec.description)),
            messages=messages,
        )


def main() -> int:
    """Without arguments: run the APEX2-038-R2 suite and print the pass token.

    With arguments: list the prompts of a stdio MCP server, e.g.
    prompt_bridge.py <mcp-server-command> [args...].
    """
    import subprocess

    if len(sys.argv) < 2:
        suite = Path(__file__).resolve().parents[2] / "tests" / "test_apex2_038_prompt_bridge.py"
        res = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(suite), "-k", "not main_pass_token"],
            capture_output=True, text=True,
        )
        print(res.stdout[-600:])
        if res.returncode != 0:
            print(res.stderr[-600:], file=sys.stderr)
            return 1
        print("APEX2-038-R2 PASS: MCP prompts/list + prompts/get bridge verified")
        return 0
    proc = subprocess.Popen(
        sys.argv[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8"
    )
    next_id = [0]

    def request(method: str, params: Dict[str, Any]) -> Any:
        next_id[0] += 1
        msg = {"jsonrpc": "2.0", "id": next_id[0], "method": method, "params": params}
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise PromptBridgeError(ERR_PROTOCOL, "server closed stdout")
        reply = json.loads(line)
        if "error" in reply:
            raise PromptBridgeError(ERR_PROTOCOL, json.dumps(reply["error"]))
        return reply.get("result")

    try:
        bridge = PromptBridge(request)
        specs = bridge.list_prompts()
        print(f"prompts: {len(specs)}")
        for s in specs:
            print(f"  {s.name}: {s.argument_names()}")
    finally:
        proc.stdin.close()
        proc.wait(timeout=5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
