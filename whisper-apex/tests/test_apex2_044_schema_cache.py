"""Tests for MCP Toolset Lazy-Loading & Schema Caching (APEX2-044-R2)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from apex.mcp_client.schema_cache import MCPSchemaCache


def test_lazy_load_and_ttl_cache():
    calls = {"count": 0}

    def load_schema():
        calls["count"] += 1
        return {"type": "object", "properties": {"path": {"type": "string"}}}

    cache = MCPSchemaCache(ttl_seconds=60.0)
    cache.register_tool("fs", "read_file", "Read a file", load_schema)

    assert calls["count"] == 0, "Schema must not load until requested"
    summaries = cache.list_summaries("fs")
    assert len(summaries) == 1 and summaries[0]["tool"] == "read_file"
    assert calls["count"] == 0

    s1 = cache.get_schema("fs", "read_file", now=100.0)
    assert s1["type"] == "object"
    assert calls["count"] == 1

    # Cached hit within TTL
    cache.get_schema("fs", "read_file", now=120.0)
    assert calls["count"] == 1

    # Expired after TTL
    cache.get_schema("fs", "read_file", now=170.0)
    assert calls["count"] == 2

    assert cache.invalidate("fs") == 1


if __name__ == "__main__":
    test_lazy_load_and_ttl_cache()
    print("APEX2-044-R2_PASS: all schema_cache tests passed")
