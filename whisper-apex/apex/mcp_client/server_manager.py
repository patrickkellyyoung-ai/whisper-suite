"""MCP Server Lifecycle Manager (APEX2-033-R2).
Manages starting, health-checking, restarting, and stopping MCP server subprocesses.
"""
import subprocess
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class MCPServerConfig:
    name: str
    command: List[str]
    cwd: Optional[str] = None
    env: Optional[Dict[str, str]] = None
    max_restarts: int = 3


@dataclass
class MCPServerState:
    config: MCPServerConfig
    process: Optional[subprocess.Popen] = None
    status: str = "stopped"
    started_at: Optional[float] = None
    restart_count: int = 0
    last_error: Optional[str] = None


class MCPServerManager:
    def __init__(self):
        self._servers: Dict[str, MCPServerState] = {}

    def register(self, config: MCPServerConfig) -> None:
        self._servers[config.name] = MCPServerState(config=config)

    def start(self, name: str) -> dict:
        if name not in self._servers:
            raise KeyError(f"Unknown MCP server: {name}")
        state = self._servers[name]
        if state.process is not None and state.process.poll() is None:
            return {"name": name, "status": "running", "pid": state.process.pid}

        try:
            proc = subprocess.Popen(
                state.config.command,
                cwd=state.config.cwd,
                env=state.config.env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            state.process = proc
            state.status = "running"
            state.started_at = time.time()
            state.last_error = None
            return {"name": name, "status": "running", "pid": proc.pid}
        except Exception as exc:
            state.status = "error"
            state.last_error = str(exc)
            raise

    def health_check(self, name: str) -> dict:
        if name not in self._servers:
            raise KeyError(f"Unknown MCP server: {name}")
        state = self._servers[name]
        if state.process is None:
            return {"name": name, "healthy": False, "status": "stopped", "pid": None}

        rc = state.process.poll()
        if rc is None:
            uptime = round(time.time() - (state.started_at or time.time()), 3)
            return {
                "name": name,
                "healthy": True,
                "status": "running",
                "pid": state.process.pid,
                "uptime_s": uptime,
                "restart_count": state.restart_count,
            }

        state.status = "crashed"
        return {
            "name": name,
            "healthy": False,
            "status": "crashed",
            "returncode": rc,
            "restart_count": state.restart_count,
        }

    def stop(self, name: str, timeout: float = 2.0) -> dict:
        if name not in self._servers:
            raise KeyError(f"Unknown MCP server: {name}")
        state = self._servers[name]
        proc = state.process
        if proc is None:
            state.status = "stopped"
            return {"name": name, "status": "stopped"}

        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=timeout)

        state.process = None
        state.status = "stopped"
        state.started_at = None
        return {"name": name, "status": "stopped"}

    def restart(self, name: str) -> dict:
        if name not in self._servers:
            raise KeyError(f"Unknown MCP server: {name}")
        state = self._servers[name]
        if state.restart_count >= state.config.max_restarts:
            raise RuntimeError(f"Max restarts ({state.config.max_restarts}) exceeded for {name}")
        self.stop(name)
        state.restart_count += 1
        info = self.start(name)
        info["restart_count"] = state.restart_count
        return info

    def list_servers(self) -> List[dict]:
        return [self.health_check(name) for name in sorted(self._servers)]
