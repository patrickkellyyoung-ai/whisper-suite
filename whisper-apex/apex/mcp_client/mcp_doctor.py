"""MCP server setup wizard & diagnostics CLI (apex mcp doctor) for Whisper APEX v2.0 Studio."""

from __future__ import annotations

import shutil
from typing import Any, Dict, List
from urllib.parse import urlparse


def diagnose_server(name: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Run diagnostic checks on a single MCP server configuration."""
    issues: List[str] = []
    checks: List[str] = []
    transport = str(cfg.get("transport", "stdio")).lower()

    if transport not in ("stdio", "http", "sse"):
        issues.append(f"Unsupported transport: {transport!r}")
    else:
        checks.append(f"transport={transport}")

    if transport == "stdio":
        cmd = str(cfg.get("command", "")).strip()
        if not cmd:
            issues.append("Missing 'command' for stdio transport")
        elif shutil.which(cmd) is None:
            issues.append(f"Command not found on PATH: {cmd!r}")
        else:
            checks.append(f"command_found={cmd}")
    elif transport in ("http", "sse"):
        url = str(cfg.get("url", "")).strip()
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            issues.append(f"Invalid URL for {transport} transport: {url!r}")
        else:
            checks.append(f"url_valid={url}")

    return {
        "name": name,
        "ok": len(issues) == 0,
        "checks": checks,
        "issues": issues,
    }


def run_doctor(mcp_servers: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Diagnose all configured MCP servers."""
    results = [diagnose_server(name, cfg) for name, cfg in sorted(mcp_servers.items())]
    healthy = sum(1 for r in results if r["ok"])
    return {
        "total_count": len(results),
        "healthy_count": healthy,
        "all_ok": healthy == len(results),
        "servers": results,
    }


def main() -> int:
    sample_config = {
        "local_python": {"transport": "stdio", "command": "python"},
        "remote_docs": {"transport": "http", "url": "https://example.com/mcp"},
        "broken_srv": {"transport": "stdio", "command": "nonexistent_mcp_bin_xyz_123"},
    }
    report = run_doctor(sample_config)
    assert report["total_count"] == 3
    assert report["healthy_count"] == 2
    assert report["all_ok"] is False

    by_name = {s["name"]: s for s in report["servers"]}
    assert by_name["local_python"]["ok"] is True
    assert by_name["remote_docs"]["ok"] is True
    assert by_name["broken_srv"]["ok"] is False

    print("PASS: APEX2-060-R2 mcp_doctor verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
