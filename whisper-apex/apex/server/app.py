"""Unified Whisper APEX Studio Live Server (http://127.0.0.1:11436).

Connects Whisper APEX to Whisper ATLAS (primary, 127.0.0.1:11435), Ollama (11434),
llama.cpp (8080), and OpenAI-compatible cloud APIs; exposes real workspace file,
terminal, autonomous agent execution, task history, and Emergency Stop APIs; and
serves the Whisper APEX Studio UI.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sqlite3
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

from apex.atlas_v3.think_ui import reasoning_spans
from apex.multimodal.diff_viewer_ui import DraftConflict, review_draft, save_reviewed_draft
from apex.server.toolbelt import TOOL_CATALOG, ApexToolbelt

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 11436
APEX_ROOT = Path(__file__).resolve().parents[2]
UI_ROOT = APEX_ROOT / "ui"
DEFAULT_DB = Path.home() / ".whisper_apex" / "apex.db"

_BLOCKED_CMD_PATTERNS = (
    r"\brm\s+-rf\s+[/\\]",
    r"\bformat\s+[a-z]:",
    r"\bdel\s+/[fsq].*\\windows",
    r"\bshutdown\b",
    r"\breg\s+delete\b",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_resolve(root: Path, rel: str) -> Path:
    root_res = root.resolve()
    target = (root_res / rel).resolve() if not Path(rel).is_absolute() else Path(rel).resolve()
    if target != root_res and root_res not in target.parents:
        raise PermissionError(f"Path escapes authorized workspace: {rel}")
    return target


class ApexStudioState:
    """Persistent WAL SQLite state + live provider health + Emergency Stop latch."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        db = Path(db_path) if db_path else DEFAULT_DB
        db.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = str(db)
        self._lock = threading.RLock()
        self.estop_engaged = False
        self.estop_reason = ""
        self.providers: dict[str, dict[str, Any]] = {
            "atlas": {"name": "Whisper ATLAS", "kind": "openai", "base_url": "http://127.0.0.1:11435", "api_key": "", "is_local": True},
            "ollama": {"name": "Ollama", "kind": "ollama", "base_url": "http://127.0.0.1:11434", "api_key": "", "is_local": True},
            "llamacpp": {"name": "llama.cpp", "kind": "openai", "base_url": "http://127.0.0.1:8080", "api_key": "", "is_local": True},
            "cloud": {"name": "Cloud OpenAI API", "kind": "openai", "base_url": os.environ.get("APEX_CLOUD_BASE_URL", ""), "api_key": os.environ.get("APEX_CLOUD_API_KEY", ""), "is_local": False},
        }
        self._events: collections.deque[dict[str, Any]] = collections.deque(maxlen=300)
        self._cast_rooms: list[dict[str, Any]] = [
            {"id": "cast-default", "name": "APEX Engineering Roundtable", "mode": "roundtable", "personas": ["Architect", "Kernel Engineer", "QA Auditor", "Security Lead", "UI Designer", "Perf Profiler"]},
        ]
        self._init_db()
        self.toolbelt = ApexToolbelt(self.db_path)
        self.log("INFO", "apex", f"Whisper APEX Studio initialized (db={self.db_path}, tools={len(TOOL_CATALOG)})")

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.db_path, timeout=15)
        c.execute("PRAGMA journal_mode=WAL")
        c.row_factory = sqlite3.Row
        return c

    def _init_db(self) -> None:
        with self._conn() as c:
            c.execute("""
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    workspace TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    steps_json TEXT NOT NULL,
                    summary TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            c.execute("""
                CREATE TABLE IF NOT EXISTS personas (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    role TEXT DEFAULT '',
                    system_prompt TEXT NOT NULL,
                    temperature REAL DEFAULT 0.3,
                    top_p REAL DEFAULT 0.95,
                    max_tokens INTEGER DEFAULT 1024,
                    repeat_penalty REAL DEFAULT 1.1,
                    updated_at TEXT NOT NULL
                )
            """)
            c.execute("""
                CREATE TABLE IF NOT EXISTS model_tweaks (
                    model_key TEXT PRIMARY KEY,
                    temperature REAL DEFAULT 0.3,
                    top_p REAL DEFAULT 0.95,
                    max_tokens INTEGER DEFAULT 1024,
                    repeat_penalty REAL DEFAULT 1.1,
                    ctx_size INTEGER DEFAULT 4096,
                    show_thinking INTEGER DEFAULT 1,
                    updated_at TEXT NOT NULL
                )
            """)
            # Seed default personas if empty
            cnt = c.execute("SELECT COUNT(*) FROM personas").fetchone()[0]
            if cnt == 0:
                now = _utc_now()
                defaults = [
                    ("apex-engineer", "APEX Engineer", "Autonomous Software Architect",
                     "You are Whisper APEX, a direct, practical autonomous software engineer. Give accurate, working code with zero fluff or placeholders.",
                     0.2, 0.95, 1536, 1.08, now),
                    ("research-analyst", "Research Analyst", "Deep Technical Researcher",
                     "You are a thorough technical research analyst. Cite concrete facts, compare tradeoffs clearly, and distinguish verified findings from hypotheses.",
                     0.4, 0.95, 2048, 1.05, now),
                    ("creative-partner", "Creative Partner", "Brainstorming & Design",
                     "You are a sharp, imaginative creative partner with a sense of humor. Help brainstorm ideas, architectures, stories, and bold product concepts.",
                     0.8, 0.95, 2048, 1.12, now),
                    ("concise-ops", "Concise Ops", "Ultra-Brief CLI Helper",
                     "Answer in the shortest, clearest way possible. Prefer commands, bullets, and exact answers over long explanations.",
                     0.1, 0.9, 512, 1.05, now),
                ]
                c.executemany(
                    "INSERT INTO personas (id, name, role, system_prompt, temperature, top_p, max_tokens, repeat_penalty, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
                    defaults,
                )
            c.commit()

    def list_personas(self) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM personas ORDER BY name").fetchall()
        return [dict(r) for r in rows]

    def save_persona(self, data: dict[str, Any]) -> dict[str, Any]:
        pid = str(data.get("id") or "").strip()
        name = str(data.get("name") or "").strip()
        if not name:
            raise ValueError("Persona name is required")
        if not pid:
            pid = re.sub(r"[^a-z0-9_-]+", "-", name.lower()).strip("-") or f"persona-{uuid.uuid4().hex[:6]}"
        rec = {
            "id": pid,
            "name": name,
            "role": str(data.get("role") or ""),
            "system_prompt": str(data.get("system_prompt") or ""),
            "temperature": float(data.get("temperature", 0.3)),
            "top_p": float(data.get("top_p", 0.95)),
            "max_tokens": int(data.get("max_tokens", 1024)),
            "repeat_penalty": float(data.get("repeat_penalty", 1.1)),
            "updated_at": _utc_now(),
        }
        with self._conn() as c:
            c.execute(
                """INSERT INTO personas (id, name, role, system_prompt, temperature, top_p, max_tokens, repeat_penalty, updated_at)
                   VALUES (:id, :name, :role, :system_prompt, :temperature, :top_p, :max_tokens, :repeat_penalty, :updated_at)
                   ON CONFLICT(id) DO UPDATE SET
                     name=excluded.name, role=excluded.role, system_prompt=excluded.system_prompt,
                     temperature=excluded.temperature, top_p=excluded.top_p, max_tokens=excluded.max_tokens,
                     repeat_penalty=excluded.repeat_penalty, updated_at=excluded.updated_at""",
                rec,
            )
            c.commit()
        self.log("INFO", "personas", f"Saved persona '{name}' ({pid})")
        return rec

    def delete_persona(self, pid: str) -> bool:
        with self._conn() as c:
            cur = c.execute("DELETE FROM personas WHERE id = ?", (pid,))
            c.commit()
            return cur.rowcount > 0

    def get_tweaks(self, model_key: str) -> dict[str, Any]:
        with self._conn() as c:
            row = c.execute("SELECT * FROM model_tweaks WHERE model_key = ?", (model_key,)).fetchone()
        if row:
            d = dict(row)
            d["show_thinking"] = bool(d["show_thinking"])
            return d
        return {
            "model_key": model_key,
            "temperature": 0.3,
            "top_p": 0.95,
            "max_tokens": 1024,
            "repeat_penalty": 1.1,
            "ctx_size": 4096,
            "show_thinking": True,
        }

    def save_tweaks(self, data: dict[str, Any]) -> dict[str, Any]:
        key = str(data.get("model_key") or "default").strip()
        rec = {
            "model_key": key,
            "temperature": float(data.get("temperature", 0.3)),
            "top_p": float(data.get("top_p", 0.95)),
            "max_tokens": int(data.get("max_tokens", 1024)),
            "repeat_penalty": float(data.get("repeat_penalty", 1.1)),
            "ctx_size": int(data.get("ctx_size", 4096)),
            "show_thinking": 1 if data.get("show_thinking", True) else 0,
            "updated_at": _utc_now(),
        }
        with self._conn() as c:
            c.execute(
                """INSERT INTO model_tweaks (model_key, temperature, top_p, max_tokens, repeat_penalty, ctx_size, show_thinking, updated_at)
                   VALUES (:model_key, :temperature, :top_p, :max_tokens, :repeat_penalty, :ctx_size, :show_thinking, :updated_at)
                   ON CONFLICT(model_key) DO UPDATE SET
                     temperature=excluded.temperature, top_p=excluded.top_p, max_tokens=excluded.max_tokens,
                     repeat_penalty=excluded.repeat_penalty, ctx_size=excluded.ctx_size,
                     show_thinking=excluded.show_thinking, updated_at=excluded.updated_at""",
                rec,
            )
            c.commit()
        self.log("INFO", "tuning", f"Saved offline tweaks for {key} (temp={rec['temperature']}, top_p={rec['top_p']}, max={rec['max_tokens']})")
        rec["show_thinking"] = bool(rec["show_thinking"])
        return rec

    def log(self, level: str, component: str, message: str) -> None:
        self._events.append({"ts": _utc_now(), "level": level, "component": component, "message": message})

    def get_logs(self, limit: int = 120) -> list[dict[str, Any]]:
        return list(self._events)[-limit:]

    def probe_providers(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for pid, cfg in self.providers.items():
            base = (cfg.get("base_url") or "").rstrip("/")
            entry: dict[str, Any] = {
                "id": pid,
                "name": cfg["name"],
                "kind": cfg["kind"],
                "base_url": base,
                "is_local": cfg["is_local"],
                "online": False,
                "models": [],
                "error": None,
            }
            if not base:
                entry["error"] = "Not configured"
                out.append(entry)
                continue
            try:
                if cfg["kind"] == "ollama":
                    req = urllib.request.Request(f"{base}/api/tags", method="GET")
                    with urllib.request.urlopen(req, timeout=2.0) as r:
                        data = json.loads(r.read().decode("utf-8"))
                    entry["online"] = True
                    entry["models"] = [
                        {"id": m.get("name") or m.get("model"), "provider": pid, "loaded": False}
                        for m in (data.get("models") or [])
                        if m.get("name") or m.get("model")
                    ]
                else:
                    headers = {}
                    if cfg.get("api_key"):
                        headers["Authorization"] = f"Bearer {cfg['api_key']}"
                    # Prefer /v1/atlas/models on ATLAS for rich loaded status
                    url = f"{base}/v1/atlas/models" if pid == "atlas" else f"{base}/v1/models"
                    req = urllib.request.Request(url, headers=headers, method="GET")
                    with urllib.request.urlopen(req, timeout=2.5) as r:
                        data = json.loads(r.read().decode("utf-8"))
                    entry["online"] = True
                    if pid == "atlas" and "models" in data:
                        entry["models"] = [
                            {
                                "id": m.get("alias") or m.get("model_id"),
                                "provider": pid,
                                "loaded": bool(m.get("loaded")),
                                "format": m.get("format", ""),
                                "size_bytes": m.get("size_bytes", 0),
                            }
                            for m in data["models"]
                        ]
                    else:
                        entry["models"] = [
                            {"id": m.get("id"), "provider": pid, "loaded": False}
                            for m in (data.get("data") or [])
                            if m.get("id")
                        ]
            except Exception as exc:
                entry["error"] = str(exc)
            out.append(entry)
        return out

    def stream_provider_chat(
        self,
        provider_id: str,
        model: str,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.3,
        top_p: float = 0.95,
        max_tokens: int = 1024,
        repeat_penalty: float = 1.1,
    ) -> Iterator[str]:
        cfg = self.providers.get(provider_id)
        if not cfg or not cfg.get("base_url"):
            raise ValueError(f"Provider '{provider_id}' is not configured")
        base = cfg["base_url"].rstrip("/")
        headers = {"Content-Type": "application/json"}
        if cfg.get("api_key"):
            headers["Authorization"] = f"Bearer {cfg['api_key']}"

        if cfg["kind"] == "ollama":
            payload = json.dumps({
                "model": model,
                "messages": messages,
                "stream": True,
                "options": {
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                    "num_predict": int(max_tokens),
                    "repeat_penalty": float(repeat_penalty),
                },
            }).encode("utf-8")
            req = urllib.request.Request(f"{base}/api/chat", data=payload, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=300.0) as resp:
                for raw_line in resp:
                    if self.estop_engaged:
                        yield "\n[EMERGENCY STOP ENGAGED]"
                        break
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    chunk = (obj.get("message") or {}).get("content") or ""
                    if chunk:
                        yield chunk
                    if obj.get("done"):
                        break
            return

        body_obj: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_tokens": int(max_tokens),
        }
        if cfg.get("is_local"):
            body_obj["repeat_penalty"] = float(repeat_penalty)
        payload = json.dumps(body_obj).encode("utf-8")
        req = urllib.request.Request(f"{base}/v1/chat/completions", data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=300.0) as resp:
            for raw_line in resp:
                if self.estop_engaged:
                    yield "\n[EMERGENCY STOP ENGAGED]"
                    break
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    evt = json.loads(data_str)
                    delta = evt.get("choices", [{}])[0].get("delta", {})
                    chunk = delta.get("content") or delta.get("reasoning_content") or ""
                    if chunk:
                        yield chunk
                except Exception:
                    continue

    def run_terminal(self, workspace: str, command: str, timeout_s: float = 30.0) -> dict[str, Any]:
        if self.estop_engaged:
            raise PermissionError("Emergency Stop is engaged — terminal execution blocked.")
        for pat in _BLOCKED_CMD_PATTERNS:
            if re.search(pat, command, re.IGNORECASE):
                raise PermissionError(f"Command blocked by APEX safety policy: {command}")
        ws = Path(workspace).resolve()
        if not ws.is_dir():
            raise FileNotFoundError(f"Workspace directory not found: {workspace}")
        t0 = time.perf_counter()
        proc = subprocess.run(
            command,
            cwd=str(ws),
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            stdin=subprocess.DEVNULL,
        )
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        self.log("INFO", "terminal", f"[{proc.returncode}] ({dt_ms}ms) {command}")
        return {
            "command": command,
            "workspace": str(ws),
            "exit_code": proc.returncode,
            "stdout": proc.stdout[-16000:],
            "stderr": proc.stderr[-8000:],
            "duration_ms": dt_ms,
        }

    def run_autonomous_task(
        self,
        goal: str,
        workspace: str,
        provider_id: str,
        model: str,
        max_steps: int = 5,
    ) -> dict[str, Any]:
        if self.estop_engaged:
            raise PermissionError("Emergency Stop is engaged — reset E-Stop before starting tasks.")
        ws = Path(workspace).resolve()
        if not ws.is_dir():
            raise FileNotFoundError(f"Workspace not found: {workspace}")

        task_id = f"task_{uuid.uuid4().hex[:10]}"
        steps: list[dict[str, Any]] = []
        now = _utc_now()
        with self._conn() as c:
            c.execute(
                "INSERT INTO tasks (id, goal, workspace, provider, model, status, steps_json, summary, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (task_id, goal, str(ws), provider_id, model, "EXECUTING", "[]", "", now, now),
            )
            c.commit()

        # Gather real workspace context (top-level files)
        files = sorted(
            str(p.relative_to(ws)).replace("\\", "/")
            for p in ws.iterdir()
            if p.name not in (".git", "node_modules", "__pycache__", "target", "venv")
        )[:40]
        steps.append({"step": 1, "tool": "repo_scan", "ok": True, "output": f"Found {len(files)} entries in {ws.name}: {', '.join(files[:15])}"})

        system_prompt = (
            "You are Whisper APEX, an autonomous software engineering agent.\n"
            + self.toolbelt.system_prompt_block(str(ws))
        )
        convo = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": goal},
        ]

        final_summary = ""
        status = "COMPLETED"
        try:
            for step_idx in range(2, max_steps + 2):
                if self.estop_engaged:
                    status = "CANCELLED"
                    final_summary = "Halted by Emergency Stop."
                    break
                reply = "".join(
                    self.stream_provider_chat(provider_id, model, convo, temperature=0.2, max_tokens=1024)
                ).strip()
                visible = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
                convo.append({"role": "assistant", "content": visible or reply})

                tool_obj = None
                m = re.search(r"\{[^{}]*\"tool\"\s*:\s*\"[^\"]+\"[^{}]*\}", visible, re.DOTALL)
                if m:
                    try:
                        tool_obj = json.loads(m.group(0))
                    except Exception:
                        tool_obj = None

                if not tool_obj:
                    steps.append({"step": step_idx, "tool": "model_response", "ok": True, "output": visible or reply})
                    final_summary = visible or reply
                    break

                tname = str(tool_obj.get("tool", ""))
                if tname == "finish":
                    final_summary = str(tool_obj.get("summary") or visible)
                    steps.append({"step": step_idx, "tool": "finish", "ok": True, "output": final_summary})
                    break
                tres = self.toolbelt.execute(tool_obj, str(ws), estop_engaged=self.estop_engaged)
                self.log("INFO", "tool", f"{tname} ok={tres['ok']} ({tres['duration_ms']}ms)")
                steps.append({"step": step_idx, "tool": tname, "ok": tres["ok"], "output": tres["output"] or tres["error"] or ""})
                convo.append({"role": "user", "content": f"Tool {tname} result (ok={tres['ok']}):\n{tres['output'] or tres['error']}"})
        except Exception as exc:
            status = "FAILED"
            final_summary = str(exc)
            steps.append({"step": len(steps) + 1, "tool": "error", "ok": False, "output": str(exc)})

        with self._conn() as c:
            c.execute(
                "UPDATE tasks SET status=?, steps_json=?, summary=?, updated_at=? WHERE id=?",
                (status, json.dumps(steps), final_summary, _utc_now(), task_id),
            )
            c.commit()
        self.log("INFO", "agent", f"Task {task_id} {status} ({len(steps)} steps) via {provider_id}/{model}")
        return {"id": task_id, "goal": goal, "workspace": str(ws), "provider": provider_id, "model": model, "status": status, "steps": steps, "summary": final_summary}

    def list_tasks(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [
            {
                "id": r["id"],
                "goal": r["goal"],
                "workspace": r["workspace"],
                "provider": r["provider"],
                "model": r["model"],
                "status": r["status"],
                "steps": json.loads(r["steps_json"]),
                "summary": r["summary"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]


class ApexStudioServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address: tuple[str, int], state: ApexStudioState, ui_root: Path):
        self.state = state
        self.ui_root = ui_root
        super().__init__(address, ApexStudioHandler)


_CTYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
}


class ApexStudioHandler(BaseHTTPRequestHandler):
    server: ApexStudioServer  # type: ignore[assignment]
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length", "0") or "0")
        return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

    def _serve_static(self, rel: str) -> None:
        clean = rel.lstrip("/") or "index.html"
        target = (self.server.ui_root / clean).resolve()
        root = self.server.ui_root.resolve()
        if not str(target).startswith(str(root)) or not target.is_file():
            self._send_json(404, {"error": f"not found: /{clean}"})
            return
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", _CTYPES.get(target.suffix.lower(), "application/octet-stream"))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        st = self.server.state

        if path == "/health":
            self._send_json(200, {"status": "ok", "service": "whisper-apex", "version": "2.0.0", "estop": st.estop_engaged, "ts": _utc_now()})
            return
        if path == "/api/v2/status":
            from apex.studio_v2 import ApexStudioV2
            v2 = ApexStudioV2().status()
            v2["estop"] = st.estop_engaged
            v2["ts"] = _utc_now()
            self._send_json(200, v2)
            return
        if path == "/api/v2/pillars":
            from apex.studio_v2 import ApexStudioV2
            self._send_json(200, {"version": "2.0.0", "pillars": ApexStudioV2().pillars})
            return
        if path == "/api/v2/overview":
            from apex.studio_v2 import ApexStudioV2
            v2 = ApexStudioV2()
            atlas_hw: dict[str, Any] = {"available": False}
            try:
                import sys as _sys
                _atlas_root = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas"
                if _atlas_root not in _sys.path:
                    _sys.path.insert(0, _atlas_root)
                from atlas.native import AtlasV3Engine
                from atlas.native.cutover.native_backend_plugin import NativeBackendPlugin
                eng = AtlasV3Engine()
                plug = NativeBackendPlugin()
                atlas_hw = {
                    "available": True,
                    "engine": eng.status(),
                    "plugin": plug.device_info(),
                }
            except Exception as exc:
                atlas_hw = {"available": False, "error": str(exc)}
            self._send_json(200, {
                "version": "2.0.0",
                "studio": v2.status(),
                "pillars": v2.pillars,
                "cast_rooms": st._cast_rooms,
                "atlas_v3": atlas_hw,
            })
            return
        if path == "/api/v2/cast":
            self._send_json(200, {"rooms": st._cast_rooms})
            return
        if path == "/api/v2/mcp/discover":
            import socket as _sock
            targets = [
                ("UEFN VibeUE MCP", "127.0.0.1", 8000),
                ("Whisper ATLAS API", "127.0.0.1", 11435),
                ("Whisper APEX Studio", "127.0.0.1", 11436),
                ("Ollama Local", "127.0.0.1", 11434),
                ("Blender MCP", "127.0.0.1", 9876),
            ]
            discovered = []
            for label, host, port in targets:
                ok = False
                try:
                    with _sock.create_connection((host, port), timeout=0.15):
                        ok = True
                except OSError:
                    ok = False
                discovered.append({"name": label, "host": host, "port": port, "online": ok})
            self._send_json(200, {"servers": discovered})
            return
        if path == "/api/providers":
            self._send_json(200, {"providers": st.probe_providers()})
            return
        if path == "/api/tasks":
            self._send_json(200, {"tasks": st.list_tasks()})
            return
        if path == "/api/logs":
            self._send_json(200, {"logs": st.get_logs()})
            return
        if path == "/api/estop":
            self._send_json(200, {"engaged": st.estop_engaged, "reason": st.estop_reason})
            return
        if path == "/api/personas":
            self._send_json(200, {"personas": st.list_personas()})
            return
        if path == "/api/tweaks":
            model_key = (qs.get("model") or ["default"])[0]
            self._send_json(200, st.get_tweaks(model_key))
            return
        if path == "/api/tools":
            self._send_json(200, {"tools": TOOL_CATALOG})
            return
        if path == "/api/workspace/files":
            root = Path((qs.get("root") or [str(APEX_ROOT)])[0]).resolve()
            if not root.is_dir():
                self._send_json(400, {"error": f"Directory not found: {root}"})
                return
            items = []
            for p in sorted(root.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
                if p.name in (".git", "__pycache__", "node_modules", ".pytest_cache"):
                    continue
                items.append({"name": p.name, "path": str(p), "is_dir": p.is_dir(), "size": 0 if p.is_dir() else p.stat().st_size})
            self._send_json(200, {"root": str(root), "items": items})
            return
        if path == "/api/workspace/download":
            root = Path((qs.get("root") or [str(APEX_ROOT)])[0])
            rel = (qs.get("path") or [""])[0]
            try:
                target = _safe_resolve(root, rel)
                if not target.is_file():
                    self._send_json(404, {"error": f"File not found: {rel}"})
                    return
                data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if path == "/api/workspace/file":
            root = Path((qs.get("root") or [str(APEX_ROOT)])[0])
            rel = (qs.get("path") or [""])[0]
            try:
                target = _safe_resolve(root, rel)
                content = target.read_text(encoding="utf-8", errors="replace")[:100_000]
                self._send_json(200, {"path": str(target), "content": content})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if path == "/" or path.startswith(("/index.html", "/js/", "/css/")):
            self._serve_static(path)
            return
        self._send_json(404, {"error": f"unknown route {path}"})

    def do_DELETE(self) -> None:  # noqa: N802
        path = urllib.parse.urlsplit(self.path).path
        st = self.server.state
        if path.startswith("/api/personas/"):
            pid = urllib.parse.unquote(path[len("/api/personas/"):])
            ok = st.delete_persona(pid)
            self._send_json(200 if ok else 404, {"deleted": ok, "id": pid})
            return
        self._send_json(404, {"error": f"unknown route {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = urllib.parse.urlsplit(self.path).path
        st = self.server.state
        try:
            body = self._read_json()
        except Exception as exc:
            self._send_json(400, {"error": f"invalid JSON: {exc}"})
            return

        if path == "/api/estop/engage":
            st.estop_engaged = True
            st.estop_reason = str(body.get("reason") or "Triggered by user from APEX Studio")
            st.log("WARN", "estop", f"EMERGENCY STOP ENGAGED: {st.estop_reason}")
            self._send_json(200, {"engaged": True, "reason": st.estop_reason})
            return
        if path == "/api/estop/reset":
            st.estop_engaged = False
            st.estop_reason = ""
            st.log("INFO", "estop", "Emergency Stop reset by user")
            self._send_json(200, {"engaged": False, "reason": ""})
            return
        if path == "/api/v2/cast":
            name = str(body.get("name") or "New Cast Room").strip()
            mode = str(body.get("mode") or "auto").strip()
            raw_personas = body.get("personas") or []
            if isinstance(raw_personas, str):
                personas = [p.strip() for p in raw_personas.split(",") if p.strip()]
            else:
                personas = [str(p).strip() for p in raw_personas if str(p).strip()]
            room = {
                "id": f"cast-{uuid.uuid4().hex[:8]}",
                "name": name,
                "mode": mode,
                "personas": personas,
            }
            st._cast_rooms.append(room)
            st.log("INFO", "v2cast", f"Created cast room '{name}' with {len(personas)} personas")
            self._send_json(201, {"room": room, "rooms": st._cast_rooms})
            return
        if path == "/api/providers/configure":
            pid = str(body.get("id") or "cloud")
            if pid not in st.providers:
                st.providers[pid] = {"name": pid, "kind": "openai", "base_url": "", "api_key": "", "is_local": False}
            if "base_url" in body:
                st.providers[pid]["base_url"] = str(body["base_url"]).strip()
            if "api_key" in body:
                st.providers[pid]["api_key"] = str(body["api_key"]).strip()
            st.log("INFO", "providers", f"Updated provider '{pid}' endpoint")
            self._send_json(200, {"ok": True, "providers": st.probe_providers()})
            return
        if path == "/api/workspace/download":
            root = Path((qs.get("root") or [str(APEX_ROOT)])[0])
            rel = (qs.get("path") or [""])[0]
            try:
                target = _safe_resolve(root, rel)
                if not target.is_file():
                    self._send_json(404, {"error": f"File not found: {rel}"})
                    return
                data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{target.name}"')
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if path == "/api/workspace/diff":
            try:
                preview = review_draft(body.get("path"), body.get("expected"), body.get("content"))
            except (TypeError, ValueError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, preview)
            return
        if path == "/api/workspace/file":
            if st.estop_engaged:
                self._send_json(403, {"error": "Emergency Stop engaged"})
                return
            try:
                target = _safe_resolve(Path(body["root"]), str(body["path"]))
                if "expected" in body:
                    with st._lock:
                        save_reviewed_draft(target, body["expected"], body.get("content"))
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(str(body.get("content", "")), encoding="utf-8")
                st.log("INFO", "workspace", f"Saved {target}")
                self._send_json(200, {"ok": True, "path": str(target), "bytes": target.stat().st_size})
            except DraftConflict as exc:
                self._send_json(409, {"error": str(exc)})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if path == "/api/terminal/run":
            try:
                res = st.run_terminal(str(body.get("workspace") or APEX_ROOT), str(body.get("command") or ""))
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if path == "/api/agent/run":
            try:
                res = st.run_autonomous_task(
                    goal=str(body.get("goal") or ""),
                    workspace=str(body.get("workspace") or APEX_ROOT),
                    provider_id=str(body.get("provider") or "atlas"),
                    model=str(body.get("model") or ""),
                    max_steps=int(body.get("max_steps") or 5),
                )
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if path == "/api/personas":
            try:
                rec = st.save_persona(body)
                self._send_json(200, {"ok": True, "persona": rec})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if path == "/api/tweaks":
            try:
                rec = st.save_tweaks(body)
                self._send_json(200, {"ok": True, "tweaks": rec})
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if path == "/api/atlas/unload":
            alias = str(body.get("model") or "")
            if not alias:
                self._send_json(400, {"error": "model is required"})
                return
            try:
                base = st.providers["atlas"]["base_url"].rstrip("/")
                req = urllib.request.Request(
                    f"{base}/v1/atlas/models/{urllib.parse.quote(alias)}/unload",
                    data=b"{}", headers={"Content-Type": "application/json"}, method="POST",
                )
                with urllib.request.urlopen(req, timeout=15) as r:
                    data = json.loads(r.read().decode("utf-8"))
                st.log("INFO", "atlas", f"Unloaded {alias} from ATLAS VRAM")
                self._send_json(200, data)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if path == "/api/tools/run":
            try:
                ws = str(body.get("workspace") or APEX_ROOT)
                res = st.toolbelt.execute(body, ws, estop_engaged=st.estop_engaged)
                st.log("INFO", "tool", f"{res['tool']} ok={res['ok']} ({res['duration_ms']}ms)")
                self._send_json(200 if res["ok"] else 400, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return
        if path == "/api/chat":
            provider_id = str(body.get("provider") or "atlas")
            model = str(body.get("model") or "")
            messages = list(body.get("messages") or [])
            system_prompt = str(body.get("system_prompt") or "").strip()
            tools_enabled = bool(body.get("tools_enabled", True))
            workspace = str(body.get("workspace") or APEX_ROOT)
            if tools_enabled:
                tool_block = st.toolbelt.system_prompt_block(workspace)
                system_prompt = f"{system_prompt}\n\n{tool_block}".strip()
            if system_prompt and (not messages or messages[0].get("role") != "system"):
                messages = [{"role": "system", "content": system_prompt}] + messages
            if not model or not messages:
                self._send_json(400, {"error": "model and messages are required"})
                return
            temp = float(body.get("temperature", 0.3))
            top_p = float(body.get("top_p", 0.95))
            max_tok = int(body.get("max_tokens", 1024))
            rep_pen = float(body.get("repeat_penalty", 1.1))
            try:
                gen = st.stream_provider_chat(
                    provider_id, model, messages,
                    temperature=temp, top_p=top_p, max_tokens=max_tok, repeat_penalty=rep_pen,
                )
                first = next(gen, "")
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                rendered: list[dict] = []

                def emit(txt: str) -> None:
                    self.wfile.write(f"data: {json.dumps({'delta': txt})}\n\n".encode("utf-8"))
                    self.wfile.flush()

                buf = first or ""
                if first:
                    emit(first)
                for chunk in gen:
                    buf += chunk
                    emit(chunk)
                rendered.extend(reasoning_spans(buf))

                # Agentic tool-call continuation (up to 4 tool rounds inside live chat)
                if tools_enabled and not st.estop_engaged:
                    convo = list(messages)
                    for _round in range(4):
                        visible = re.sub(r"<think>.*?</think>", "", buf, flags=re.DOTALL).strip()
                        m = re.search(r"\{[^{}]*\"tool\"\s*:\s*\"[^\"]+\"[^{}]*\}", visible, re.DOTALL)
                        if not m:
                            break
                        try:
                            tool_obj = json.loads(m.group(0))
                        except Exception:
                            break
                        tname = str(tool_obj.get("tool", ""))
                        if not tname or tname == "finish":
                            break
                        tres = st.toolbelt.execute(tool_obj, workspace, estop_engaged=st.estop_engaged)
                        st.log("INFO", "chat-tool", f"{tname} ok={tres['ok']} ({tres['duration_ms']}ms)")
                        preview = (tres["output"] or tres["error"] or "")[:600]
                        tool_text = f"\n\n[Tool: {tname} · {'OK' if tres['ok'] else 'ERR'} · {tres['duration_ms']}ms]\n{preview}\n\n"
                        emit(tool_text)
                        rendered.append({"reasoning": False, "text": tool_text})
                        convo.append({"role": "assistant", "content": visible})
                        convo.append({"role": "user", "content": f"Tool {tname} result (ok={tres['ok']}):\n{tres['output'] or tres['error']}"})
                        buf = ""
                        for chunk in st.stream_provider_chat(
                            provider_id, model, convo,
                            temperature=temp, top_p=top_p, max_tokens=max_tok, repeat_penalty=rep_pen,
                        ):
                            buf += chunk
                            emit(chunk)
                        rendered.extend(reasoning_spans(buf))

                self.wfile.write(f"data: {json.dumps({'chat_parts': rendered})}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            return
        self._send_json(404, {"error": f"unknown route {path}"})


def run_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, db_path: str | None = None) -> None:
    st = ApexStudioState(db_path=db_path)
    srv = ApexStudioServer((host, port), st, UI_ROOT)
    print(f"Whisper APEX Studio listening on http://{host}:{port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Whisper APEX Studio...")
    finally:
        srv.server_close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="apex serve", description="Start Whisper APEX Studio Server")
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--db", default=None)
    ns = p.parse_args(argv)
    run_server(host=ns.host, port=ns.port, db_path=ns.db)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
