"""Workspace mcp_servers.json Config Loader & Hot-Reload Watcher (APEX2-039-R2)."""
import hashlib
import json
from pathlib import Path
from typing import Callable, Dict, Optional


class MCPConfigWatcher:
    def __init__(
        self,
        config_path: str | Path,
        on_reload: Optional[Callable[[Dict[str, dict]], None]] = None,
    ):
        self.config_path = Path(config_path)
        self.on_reload = on_reload
        self._last_hash: Optional[str] = None
        self._servers: Dict[str, dict] = {}

    def load(self) -> Dict[str, dict]:
        if not self.config_path.exists():
            self._servers = {}
            self._last_hash = None
            return {}

        raw = self.config_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw.decode("utf-8"))
        servers = data.get("mcpServers", data.get("servers", {}))
        if not isinstance(servers, dict):
            raise ValueError("mcp_servers.json 'mcpServers' must be a JSON object")

        validated: Dict[str, dict] = {}
        for name, cfg in servers.items():
            if not isinstance(cfg, dict) or "command" not in cfg:
                raise ValueError(f"Invalid MCP server entry '{name}': missing 'command'")
            validated[name] = {
                "command": cfg["command"],
                "args": list(cfg.get("args", [])),
                "env": dict(cfg.get("env", {})),
                "enabled": bool(cfg.get("enabled", True)),
            }

        self._servers = validated
        self._last_hash = digest
        return dict(self._servers)

    def poll(self) -> bool:
        if not self.config_path.exists():
            if self._last_hash is not None:
                self._servers = {}
                self._last_hash = None
                if self.on_reload:
                    self.on_reload({})
                return True
            return False

        raw = self.config_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != self._last_hash:
            loaded = self.load()
            if self.on_reload:
                self.on_reload(loaded)
            return True
        return False

    def get_servers(self) -> Dict[str, dict]:
        return dict(self._servers)
