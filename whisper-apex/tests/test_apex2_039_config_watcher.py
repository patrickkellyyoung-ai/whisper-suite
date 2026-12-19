"""Tests for Workspace mcp_servers.json Config Loader & Hot-Reload Watcher (APEX2-039-R2)."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from apex.mcp_client.config_watcher import MCPConfigWatcher


def test_load_and_hot_reload():
    with tempfile.TemporaryDirectory() as tmp:
        cfg_file = Path(tmp) / "mcp_servers.json"
        cfg_file.write_text(json.dumps({
            "mcpServers": {
                "fs": {"command": "npx", "args": ["-y", "mcp-fs"], "enabled": True}
            }
        }), encoding="utf-8")

        reloads = []
        watcher = MCPConfigWatcher(cfg_file, on_reload=lambda s: reloads.append(s))
        loaded = watcher.load()
        assert "fs" in loaded
        assert watcher.poll() is False

        cfg_file.write_text(json.dumps({
            "mcpServers": {
                "fs": {"command": "npx", "args": ["-y", "mcp-fs"], "enabled": True},
                "git": {"command": "uvx", "args": ["mcp-server-git"], "enabled": True},
            }
        }), encoding="utf-8")

        assert watcher.poll() is True
        assert len(reloads) == 1
        assert "git" in watcher.get_servers()


if __name__ == "__main__":
    test_load_and_hot_reload()
    print("APEX2-039-R2_PASS: all config_watcher tests passed")
