"""MCP tools/list discovery & JSON Schema -> OpenAI tool converter for Whisper APEX v2.0 Studio."""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _normalize_schema(schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not schema or not isinstance(schema, dict):
        return {"type": "object", "properties": {}, "required": []}
    out = dict(schema)
    out.setdefault("type", "object")
    if out["type"] == "object":
        out.setdefault("properties", {})
    return out


def mcp_tool_to_openai(
    mcp_tool: Dict[str, Any],
    server_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Convert a single MCP tools/list item into an OpenAI tool definition."""
    raw_name = str(mcp_tool.get("name", "")).strip()
    if not raw_name:
        raise ValueError("MCP tool definition missing 'name'")
    fn_name = f"{server_name}__{raw_name}" if server_name else raw_name
    description = str(mcp_tool.get("description") or f"MCP tool {raw_name}").strip()
    params = _normalize_schema(mcp_tool.get("inputSchema"))
    return {
        "type": "function",
        "function": {
            "name": fn_name,
            "description": description,
            "parameters": params,
        },
    }


def convert_tools_list(
    mcp_tools: Iterable[Dict[str, Any]],
    server_name: Optional[str] = None,
    include_only: Optional[Iterable[str]] = None,
) -> List[Dict[str, Any]]:
    """Convert a list of MCP tools into OpenAI tool definitions."""
    allowed = set(include_only) if include_only is not None else None
    result: List[Dict[str, Any]] = []
    for tool in mcp_tools:
        name = tool.get("name")
        if allowed is not None and name not in allowed:
            continue
        result.append(mcp_tool_to_openai(tool, server_name=server_name))
    return result


def openai_call_to_mcp(tool_call: Dict[str, Any]) -> Tuple[Optional[str], str, Dict[str, Any]]:
    """Parse an OpenAI tool_call back into (server_name, tool_name, arguments_dict)."""
    fn = tool_call.get("function") or {}
    full_name = str(fn.get("name", "")).strip()
    if not full_name:
        raise ValueError("OpenAI tool_call missing function.name")
    if "__" in full_name:
        server_name, tool_name = full_name.split("__", 1)
    else:
        server_name, tool_name = None, full_name

    raw_args = fn.get("arguments", "{}")
    if isinstance(raw_args, str):
        args = json.loads(raw_args) if raw_args.strip() else {}
    elif isinstance(raw_args, dict):
        args = dict(raw_args)
    else:
        raise ValueError(f"Unsupported arguments type: {type(raw_args).__name__}")
    return server_name, tool_name, args


def main() -> int:
    mcp_tools = [
        {
            "name": "search_docs",
            "description": "Search local documentation by query.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
        {
            "name": "ping",
            "description": "Health check.",
        },
    ]

    oai_tools = convert_tools_list(mcp_tools, server_name="docs")
    assert len(oai_tools) == 2
    assert oai_tools[0]["type"] == "function"
    assert oai_tools[0]["function"]["name"] == "docs__search_docs"
    assert oai_tools[0]["function"]["parameters"]["required"] == ["query"]
    assert oai_tools[1]["function"]["parameters"] == {"type": "object", "properties": {}, "required": []}

    srv, name, args = openai_call_to_mcp(
        {"function": {"name": "docs__search_docs", "arguments": '{"query": "sqlite", "limit": 3}'}}
    )
    assert srv == "docs"
    assert name == "search_docs"
    assert args == {"query": "sqlite", "limit": 3}

    print("PASS: APEX2-035-R2 tool_adapter verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
