"""MCP Toolset Lazy-Loading & Schema Caching (APEX2-044-R2).
Keeps prompt bloat low by indexing lightweight tool summaries and hydrating
full JSON schemas on demand with TTL caching.
"""
import time
from typing import Callable, Dict, List, Optional


class MCPSchemaCache:
    def __init__(self, ttl_seconds: float = 300.0):
        self.ttl_seconds = ttl_seconds
        self._summaries: Dict[str, Dict[str, str]] = {}
        self._schemas: Dict[str, tuple[float, dict]] = {}
        self._loaders: Dict[str, Callable[[], dict]] = {}

    def register_tool(
        self,
        server_name: str,
        tool_name: str,
        description: str,
        schema_loader: Callable[[], dict],
    ) -> None:
        key = f"{server_name}.{tool_name}"
        self._summaries[key] = {
            "server": server_name,
            "tool": tool_name,
            "description": description,
        }
        self._loaders[key] = schema_loader

    def list_summaries(self, server_name: Optional[str] = None) -> List[Dict[str, str]]:
        items = list(self._summaries.values())
        if server_name is not None:
            items = [i for i in items if i["server"] == server_name]
        return sorted(items, key=lambda i: (i["server"], i["tool"]))

    def get_schema(self, server_name: str, tool_name: str, now: Optional[float] = None) -> dict:
        key = f"{server_name}.{tool_name}"
        if key not in self._loaders:
            raise KeyError(f"Unregistered MCP tool: {key}")

        ts = time.time() if now is None else now
        cached = self._schemas.get(key)
        if cached is not None:
            cached_at, schema = cached
            if (ts - cached_at) < self.ttl_seconds:
                return schema

        schema = self._loaders[key]()
        self._schemas[key] = (ts, schema)
        return schema

    def invalidate(self, server_name: Optional[str] = None) -> int:
        if server_name is None:
            count = len(self._schemas)
            self._schemas.clear()
            return count
        prefix = f"{server_name}."
        keys = [k for k in self._schemas if k.startswith(prefix)]
        for k in keys:
            del self._schemas[k]
        return len(keys)
