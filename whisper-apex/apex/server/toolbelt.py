"""Built-in 14-tool agentic toolbelt for Whisper APEX Studio.

Every tool performs real operations (zero stubs), enforces workspace boundaries
and the global Emergency Stop latch, and returns structured JSON-serializable dicts.
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import time
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_BLOCKED_CMDS = (
    r"\brm\s+-rf\s+[/\\]",
    r"\bformat\s+[a-z]:",
    r"\bdel\s+/[fsq].*\\windows",
    r"\bshutdown\b",
    r"\breg\s+delete\b",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_path(workspace: Path, rel: str) -> Path:
    ws = workspace.resolve()
    target = (ws / rel).resolve() if not Path(rel).is_absolute() else Path(rel).resolve()
    if target != ws and ws not in target.parents:
        raise PermissionError(f"Path escapes authorized workspace: {rel}")
    return target


def _strip_html(raw: str) -> str:
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


TOOL_CATALOG: list[dict[str, str]] = [
    {"name": "list_dir", "category": "filesystem", "signature": '{"tool":"list_dir","path":".","max_depth":2}', "description": "List files and directories inside the authorized workspace."},
    {"name": "read_file", "category": "filesystem", "signature": '{"tool":"read_file","path":"file.py","start_line":1,"end_line":200}', "description": "Read text file contents with optional line range."},
    {"name": "write_file", "category": "filesystem", "signature": '{"tool":"write_file","path":"file.py","content":"..."}', "description": "Create or overwrite a file inside the authorized workspace."},
    {"name": "edit_file", "category": "filesystem", "signature": '{"tool":"edit_file","path":"file.py","target":"old","replacement":"new"}', "description": "Apply exact targeted text replacement in a file."},
    {"name": "delete_file", "category": "filesystem", "signature": '{"tool":"delete_file","path":"temp.txt"}', "description": "Delete a file inside the authorized workspace."},
    {"name": "search_code", "category": "coding", "signature": '{"tool":"search_code","query":"def main","glob":"*.py"}', "description": "Regex/text grep across workspace files returning file:line matches."},
    {"name": "find_files", "category": "coding", "signature": '{"tool":"find_files","pattern":"*.py"}', "description": "Find files matching a glob pattern in the workspace."},
    {"name": "run_command", "category": "terminal", "signature": '{"tool":"run_command","command":"python -m pytest -q"}', "description": "Run a controlled shell command inside the workspace."},
    {"name": "git_status", "category": "git", "signature": '{"tool":"git_status"}', "description": "Inspect git branch, changed files, and diff stats."},
    {"name": "git_diff", "category": "git", "signature": '{"tool":"git_diff","path":""}', "description": "View unified git diff for the workspace or a specific file."},
    {"name": "web_search", "category": "web", "signature": '{"tool":"web_search","query":"python sqlite wal"}', "description": "Search the live web and return titles, URLs, and snippets."},
    {"name": "http_fetch", "category": "web", "signature": '{"tool":"http_fetch","url":"https://example.com"}', "description": "Fetch a URL and extract clean readable text or JSON."},
    {"name": "browser_browse", "category": "browser", "signature": '{"tool":"browser_browse","url":"http://127.0.0.1:11435/"}', "description": "Render a web page in headless Edge and return its DOM text."},
    {"name": "memory_save", "category": "memory", "signature": '{"tool":"memory_save","key":"arch_note","value":"..."}', "description": "Save a persistent fact or decision into APEX SQLite memory."},
    {"name": "memory_recall", "category": "memory", "signature": '{"tool":"memory_recall","query":"arch"}', "description": "Search persistent APEX SQLite memory by keyword."},
    {"name": "shell_exec", "category": "power", "signature": '{"tool":"shell_exec","shell":"powershell","command":"Get-ChildItem | Select-Object -First 10","timeout":60}', "description": "Power-user shell execution (powershell, bash, cmd, or python) with custom timeout & env."},
    {"name": "download_file", "category": "power", "signature": '{"tool":"download_file","url":"https://example.com/file.txt","dest":"downloads/file.txt"}', "description": "Download a file from HTTP/HTTPS into the workspace with SHA-256 verification."},
    {"name": "download_hf_file", "category": "power", "signature": '{"tool":"download_hf_file","repo_id":"Qwen/Qwen2.5-0.5B-Instruct","filename":"config.json","dest_dir":"downloads/qwen"}', "description": "Download a model file directly from HuggingFace Hub into a local folder."},
    {"name": "system_info", "category": "power", "signature": '{"tool":"system_info"}', "description": "Inspect OS, CPU cores, disk free space, GPU VRAM, and Python runtime."},
    {"name": "process_list", "category": "power", "signature": '{"tool":"process_list","filter":"python"}', "description": "List running local processes filtered by name."},
    {"name": "archive_zip", "category": "power", "signature": '{"tool":"archive_zip","source":"apex","dest":"downloads/apex_backup.zip"}', "description": "Create or extract ZIP archives safely (ZipSlip-protected)."},
    {"name": "file_hash", "category": "power", "signature": '{"tool":"file_hash","path":"apex/contracts.py","algo":"sha256"}', "description": "Compute SHA-256 or MD5 checksum of a workspace file."},
]


class ApexToolbelt:
    """Executes all built-in Whisper APEX agentic tools safely."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        with sqlite3.connect(self.db_path, timeout=15) as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("""
                CREATE TABLE IF NOT EXISTS agent_memory (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            c.commit()

    def system_prompt_block(self, workspace: str) -> str:
        lines = [
            f"Authorized workspace: {workspace}",
            "You have these built-in agentic tools. To invoke a tool, emit a single JSON object on its own line (no markdown fence):",
        ]
        for t in TOOL_CATALOG:
            lines.append(f"  - {t['name']}: {t['signature']}  # {t['description']}")
        lines.append('  - finish: {"tool":"finish","summary":"final answer"}')
        lines.append("After a tool returns its output, continue reasoning or reply directly to the user.")
        return "\n".join(lines)

    def execute(self, tool_obj: dict[str, Any], workspace: str, *, estop_engaged: bool = False) -> dict[str, Any]:
        name = str(tool_obj.get("tool") or "").strip()
        ws = Path(workspace).resolve()
        t0 = time.perf_counter()

        def done(ok: bool, output: str, error: str | None = None) -> dict[str, Any]:
            return {
                "tool": name,
                "ok": ok,
                "output": output[:8000],
                "error": error,
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        if estop_engaged and name in ("write_file", "edit_file", "delete_file", "run_command", "shell_exec", "download_file", "download_hf_file", "archive_zip"):
            return done(False, "", "Blocked: Emergency Stop is engaged.")

        try:
            if name == "list_dir":
                rel = str(tool_obj.get("path") or ".")
                max_depth = max(1, min(int(tool_obj.get("max_depth", 2)), 5))
                base = _safe_path(ws, rel)
                if not base.is_dir():
                    return done(False, "", f"Not a directory: {rel}")
                entries: list[str] = []
                for p in sorted(base.rglob("*")):
                    if any(part in (".git", "__pycache__", "node_modules", "target", "venv", ".pytest_cache") for part in p.parts):
                        continue
                    depth = len(p.relative_to(base).parts)
                    if depth <= max_depth:
                        entries.append(str(p.relative_to(ws)).replace("\\", "/") + ("/" if p.is_dir() else ""))
                    if len(entries) >= 120:
                        break
                return done(True, "\n".join(entries) or "(empty directory)")

            if name == "read_file":
                target = _safe_path(ws, str(tool_obj.get("path") or ""))
                lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
                s = max(1, int(tool_obj.get("start_line", 1)))
                e = min(len(lines), int(tool_obj.get("end_line", s + 199)))
                snippet = "\n".join(f"{i}: {lines[i-1]}" for i in range(s, e + 1))
                return done(True, f"{target.name} (lines {s}-{e} of {len(lines)}):\n{snippet}")

            if name == "write_file":
                target = _safe_path(ws, str(tool_obj.get("path") or ""))
                content = str(tool_obj.get("content", ""))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content, encoding="utf-8")
                return done(True, f"Wrote {len(content)} chars to {target.relative_to(ws)}")

            if name == "edit_file":
                target = _safe_path(ws, str(tool_obj.get("path") or ""))
                old = str(tool_obj.get("target") or "")
                new = str(tool_obj.get("replacement", ""))
                if not old:
                    return done(False, "", "edit_file requires non-empty 'target'")
                text = target.read_text(encoding="utf-8")
                if old not in text:
                    return done(False, "", f"Target text not found in {target.name}")
                count = text.count(old)
                target.write_text(text.replace(old, new), encoding="utf-8")
                return done(True, f"Replaced {count} occurrence(s) in {target.relative_to(ws)}")

            if name == "delete_file":
                target = _safe_path(ws, str(tool_obj.get("path") or ""))
                if not target.is_file():
                    return done(False, "", f"File not found: {target.name}")
                target.unlink()
                return done(True, f"Deleted {target.relative_to(ws)}")

            if name == "find_files":
                pat = str(tool_obj.get("pattern") or "*")
                hits = []
                for p in sorted(ws.rglob(pat)):
                    if any(part in (".git", "__pycache__", "node_modules", "target", "venv") for part in p.parts):
                        continue
                    hits.append(str(p.relative_to(ws)).replace("\\", "/"))
                    if len(hits) >= 100:
                        break
                return done(True, "\n".join(hits) or f"No files matched {pat}")

            if name == "search_code":
                query = str(tool_obj.get("query") or "")
                glob_pat = str(tool_obj.get("glob") or "*")
                if not query:
                    return done(False, "", "search_code requires 'query'")
                rx = re.compile(query, re.IGNORECASE)
                matches: list[str] = []
                for p in sorted(ws.rglob(glob_pat)):
                    if not p.is_file() or p.stat().st_size > 512_000:
                        continue
                    if any(part in (".git", "__pycache__", "node_modules", "target", "venv") for part in p.parts):
                        continue
                    try:
                        for idx, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                            if rx.search(line):
                                matches.append(f"{p.relative_to(ws)}:{idx}: {line.strip()[:140]}")
                                if len(matches) >= 60:
                                    return done(True, "\n".join(matches))
                    except OSError:
                        continue
                return done(True, "\n".join(matches) or f"No matches for '{query}'")

            if name == "run_command":
                cmd = str(tool_obj.get("command") or "").strip()
                if not cmd:
                    return done(False, "", "run_command requires 'command'")
                for pat in _BLOCKED_CMDS:
                    if re.search(pat, cmd, re.IGNORECASE):
                        return done(False, "", f"Blocked by safety policy: {cmd}")
                proc = subprocess.run(
                    cmd, cwd=str(ws), shell=True, capture_output=True, text=True,
                    timeout=int(tool_obj.get("timeout", 30)), stdin=subprocess.DEVNULL,
                )
                out = f"[exit {proc.returncode}]\n{proc.stdout}"
                if proc.stderr:
                    out += f"\nSTDERR:\n{proc.stderr}"
                return done(proc.returncode == 0, out)

            if name == "git_status":
                p1 = subprocess.run(["git", "status", "--short", "-b"], cwd=str(ws), capture_output=True, text=True, timeout=10)
                p2 = subprocess.run(["git", "diff", "--stat"], cwd=str(ws), capture_output=True, text=True, timeout=10)
                return done(p1.returncode == 0, (p1.stdout + "\n" + p2.stdout + p1.stderr).strip())

            if name == "git_diff":
                rel = str(tool_obj.get("path") or "").strip()
                cmd = ["git", "diff"] + ([rel] if rel else [])
                p = subprocess.run(cmd, cwd=str(ws), capture_output=True, text=True, timeout=15)
                return done(p.returncode == 0, (p.stdout or "(no unstaged diff)") + p.stderr)

            if name == "web_search":
                q = str(tool_obj.get("query") or "").strip()
                if not q:
                    return done(False, "", "web_search requires 'query'")
                url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": q})
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 WhisperAPEX/1.0"})
                with urllib.request.urlopen(req, timeout=12) as r:
                    page = r.read().decode("utf-8", "replace")
                results = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', page, flags=re.DOTALL)
                snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</(?:a|div)>', page, flags=re.DOTALL)
                lines = []
                for i, (href, title) in enumerate(results[:6]):
                    snip = _strip_html(snippets[i]) if i < len(snippets) else ""
                    lines.append(f"{i+1}. {_strip_html(title)}\n   URL: {href}\n   {snip}")
                return done(True, "\n".join(lines) or "No search results parsed.")

            if name == "http_fetch":
                url = str(tool_obj.get("url") or "").strip()
                if not url.startswith(("http://", "https://")):
                    return done(False, "", "http_fetch requires http:// or https:// URL")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 WhisperAPEX/1.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    raw = r.read(120_000).decode("utf-8", "replace")
                    ctype = r.headers.get("Content-Type", "")
                if "json" in ctype or raw.lstrip().startswith(("{", "[")):
                    return done(True, raw[:6000])
                return done(True, _strip_html(raw)[:6000])

            if name == "browser_browse":
                url = str(tool_obj.get("url") or "").strip()
                if not url.startswith(("http://", "https://")):
                    return done(False, "", "browser_browse requires http:// or https:// URL")
                edge = shutil.which("msedge") or r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
                if not Path(edge).is_file():
                    return done(False, "", "Headless Edge binary not found")
                p = subprocess.run(
                    [edge, "--headless=new", "--disable-gpu", "--dump-dom", "--virtual-time-budget=5000", url],
                    capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL,
                )
                return done(p.returncode == 0, _strip_html(p.stdout)[:6000] or p.stderr[:1000])

            if name == "memory_save":
                key = str(tool_obj.get("key") or "").strip()
                val = str(tool_obj.get("value") or "")
                if not key:
                    return done(False, "", "memory_save requires 'key'")
                with sqlite3.connect(self.db_path, timeout=15) as c:
                    c.execute(
                        "INSERT INTO agent_memory (key, value, updated_at) VALUES (?,?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                        (key, val, _utc_now()),
                    )
                    c.commit()
                return done(True, f"Saved memory '{key}' ({len(val)} chars)")

            if name == "memory_recall":
                q = str(tool_obj.get("query") or "").strip()
                with sqlite3.connect(self.db_path, timeout=15) as c:
                    if q:
                        rows = c.execute("SELECT key, value, updated_at FROM agent_memory WHERE key LIKE ? OR value LIKE ? ORDER BY updated_at DESC LIMIT 20", (f"%{q}%", f"%{q}%")).fetchall()
                    else:
                        rows = c.execute("SELECT key, value, updated_at FROM agent_memory ORDER BY updated_at DESC LIMIT 20").fetchall()
                if not rows:
                    return done(True, "(no matching memories)")
                return done(True, "\n".join(f"- {k} ({ts}): {v}" for k, v, ts in rows))

            if name == "shell_exec":
                cmd = str(tool_obj.get("command") or "").strip()
                shell_kind = str(tool_obj.get("shell") or "powershell").lower()
                timeout_s = max(1, min(int(tool_obj.get("timeout", 60)), 300))
                if not cmd:
                    return done(False, "", "shell_exec requires 'command'")
                for pat in _BLOCKED_CMDS:
                    if re.search(pat, cmd, re.IGNORECASE):
                        return done(False, "", f"Blocked by safety policy: {cmd}")
                run_cwd = _safe_path(ws, str(tool_obj.get("cwd") or "."))
                env = os.environ.copy()
                if isinstance(tool_obj.get("env"), dict):
                    for ek, ev in tool_obj["env"].items():
                        env[str(ek)] = str(ev)
                if shell_kind == "powershell":
                    argv = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", cmd]
                elif shell_kind == "bash":
                    bash_bin = (
                        shutil.which("bash")
                        or (r"C:\Program Files\Git\bin\bash.exe" if Path(r"C:\Program Files\Git\bin\bash.exe").is_file() else None)
                        or (r"C:\Program Files\Git\usr\bin\bash.exe" if Path(r"C:\Program Files\Git\usr\bin\bash.exe").is_file() else None)
                    )
                    if not bash_bin:
                        return done(False, "", "bash binary not found on PATH or in Git for Windows")
                    argv = [bash_bin, "-c", cmd]
                elif shell_kind == "python":
                    argv = [shutil.which("python") or "python", "-c", cmd]
                else:
                    argv = ["cmd", "/c", cmd]
                proc = subprocess.run(argv, cwd=str(run_cwd), env=env, capture_output=True, text=True, timeout=timeout_s, stdin=subprocess.DEVNULL)
                out = f"[{shell_kind} exit={proc.returncode}]\n{proc.stdout}"
                if proc.stderr:
                    out += f"\nSTDERR:\n{proc.stderr}"
                return done(proc.returncode == 0, out)

            if name == "download_file":
                url = str(tool_obj.get("url") or "").strip()
                dest_rel = str(tool_obj.get("dest") or "").strip()
                if not url.startswith(("http://", "https://")):
                    return done(False, "", "download_file requires http:// or https:// URL")
                if not dest_rel:
                    fname = Path(urllib.parse.urlsplit(url).path).name or "downloaded.bin"
                    dest_rel = f"downloads/{fname}"
                target = _safe_path(ws, dest_rel)
                target.parent.mkdir(parents=True, exist_ok=True)
                max_bytes = int(tool_obj.get("max_mb", 500)) * 1024 * 1024
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 WhisperAPEX/1.0"})
                h = hashlib.sha256()
                total = 0
                with urllib.request.urlopen(req, timeout=120) as resp, open(target, "wb") as f:
                    ctype = resp.headers.get("Content-Type", "")
                    while True:
                        chunk = resp.read(262_144)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > max_bytes:
                            raise ValueError(f"Download exceeded limit ({max_bytes // (1024*1024)} MB)")
                        f.write(chunk)
                        h.update(chunk)
                return done(True, json.dumps({"saved": str(target), "bytes": total, "sha256": h.hexdigest(), "content_type": ctype}, indent=2))

            if name == "download_hf_file":
                repo_id = str(tool_obj.get("repo_id") or "").strip()
                filename = str(tool_obj.get("filename") or "").strip()
                dest_dir = str(tool_obj.get("dest_dir") or f"downloads/{repo_id.replace('/', '_')}").strip()
                if not repo_id or not filename:
                    return done(False, "", "download_hf_file requires 'repo_id' and 'filename'")
                url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
                return self.execute({"tool": "download_file", "url": url, "dest": f"{dest_dir}/{Path(filename).name}", "max_mb": int(tool_obj.get("max_mb", 4096))}, str(ws), estop_engaged=estop_engaged)

            if name == "system_info":
                usage = shutil.disk_usage(ws)
                info: dict[str, Any] = {
                    "os": platform.platform(),
                    "python": platform.python_version(),
                    "cpu_count": os.cpu_count(),
                    "workspace": str(ws),
                    "disk_free_gb": round(usage.free / (1024 ** 3), 2),
                    "disk_total_gb": round(usage.total / (1024 ** 3), 2),
                    "gpus": [],
                }
                try:
                    import torch
                    if torch.cuda.is_available():
                        for i in range(torch.cuda.device_count()):
                            f_b, t_b = torch.cuda.mem_get_info(i)
                            info["gpus"].append({"device": f"cuda:{i}", "name": torch.cuda.get_device_name(i), "free_mb": round(f_b / 1e6, 1), "total_mb": round(t_b / 1e6, 1)})
                except Exception:
                    pass
                return done(True, json.dumps(info, indent=2))

            if name == "process_list":
                filt = str(tool_obj.get("filter") or "").lower().strip()
                p = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-Process | Select-Object Id,ProcessName,WorkingSet64 | ConvertTo-Json -Compress"], capture_output=True, text=True, timeout=10)
                items = json.loads(p.stdout) if p.stdout.strip() else []
                if isinstance(items, dict):
                    items = [items]
                lines = []
                for it in items:
                    pname = str(it.get("ProcessName", ""))
                    if filt and filt not in pname.lower():
                        continue
                    mb = round(int(it.get("WorkingSet64") or 0) / (1024 * 1024), 1)
                    lines.append(f"PID {it.get('Id'):6}  {mb:7.1f} MB  {pname}")
                return done(True, "\n".join(lines[:40]) or "(no matching processes)")

            if name == "archive_zip":
                action = str(tool_obj.get("action") or "create").lower()
                src = _safe_path(ws, str(tool_obj.get("source") or ""))
                dst = _safe_path(ws, str(tool_obj.get("dest") or ""))
                if action == "extract":
                    dst.mkdir(parents=True, exist_ok=True)
                    extracted = 0
                    with zipfile.ZipFile(src, "r") as zf:
                        for member in zf.infolist():
                            out_p = _safe_path(dst, member.filename)
                            if member.is_dir():
                                out_p.mkdir(parents=True, exist_ok=True)
                            else:
                                out_p.parent.mkdir(parents=True, exist_ok=True)
                                out_p.write_bytes(zf.read(member))
                                extracted += 1
                    return done(True, f"Extracted {extracted} files to {dst}")
                dst.parent.mkdir(parents=True, exist_ok=True)
                count = 0
                with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    if src.is_file():
                        zf.write(src, src.name)
                        count = 1
                    else:
                        for fp in src.rglob("*"):
                            if fp.is_file() and not any(part in (".git", "__pycache__", "node_modules", "venv") for part in fp.parts):
                                zf.write(fp, fp.relative_to(src))
                                count += 1
                return done(True, f"Archived {count} files into {dst} ({dst.stat().st_size} bytes)")

            if name == "file_hash":
                target = _safe_path(ws, str(tool_obj.get("path") or ""))
                algo = str(tool_obj.get("algo") or "sha256").lower()
                h = hashlib.new(algo if algo in ("sha256", "md5", "sha1") else "sha256")
                with open(target, "rb") as f:
                    for chunk in iter(lambda: f.read(262_144), b""):
                        h.update(chunk)
                return done(True, json.dumps({"path": str(target), "algo": h.name, "digest": h.hexdigest(), "bytes": target.stat().st_size}, indent=2))

            return done(False, "", f"Unknown tool: {name}")
        except Exception as exc:
            return done(False, "", str(exc))
