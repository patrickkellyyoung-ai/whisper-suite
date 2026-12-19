"""WHISP-136: Whisper IDE local backend server (CLI/LSP/APEX bridge).

Loopback-only HTTP backend the optional Whisper IDE talks to. It contains
NO private compiler: every action delegates to the standalone toolchain
in ``whisper_lang.cli.main`` (check/run/build-transpile/fmt/lint) — the
exact same code paths as the terminal CLI — and chat completions are
bridged to a configured APEX ``ModelProvider`` when one is supplied
(structured 503 when not, never fabricated text).

Routes (JSON in/out, structured errors ``{"error": {"code", "message"}}``):
  GET  /health                    {ok, version, loopback}
  POST /api/check   {source}      -> {ok, errors[]}
  POST /api/run     {source}      -> {ok, output[], error?}
  POST /api/build   {source}      -> {ok, artifact}  (standalone script text)
  POST /api/format  {source}      -> {ok, formatted}
  POST /api/lint    {source}      -> {ok, findings[{severity,message}]}
  GET  /api/lsp/capabilities      -> {capabilities, serverInfo}
  POST /api/apex/chat {messages}  -> {content, provider} | 503 unconfigured
Bodies are capped (default 1 MiB -> 413); binding defaults to 127.0.0.1.
"""
from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from whisper_lang import __version__
from whisper_lang.cli.main import (
    WhisperCLIError,
    check_source,
    format_source,
    lint_source,
    run_source,
    transpile,
)

MAX_BODY = 1_000_000


def _err(code: str, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}


def make_handler(apex_provider=None, apex_model: str = "apex-default", max_body: int = MAX_BODY):
    from ide.debug_bridge import DebuggerBridge

    debugger = DebuggerBridge()
    class Handler(BaseHTTPRequestHandler):
        debug_bridge = debugger
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # keep test/server logs clean
            pass

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _read_json(self) -> dict | None:
            length = int(self.headers.get("Content-Length") or 0)
            if length > max_body:
                self._send(413, _err("BODY_TOO_LARGE", f"body exceeds {max_body} bytes"))
                return None
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw.decode("utf-8") or "{}")
            except (ValueError, UnicodeDecodeError) as exc:
                self._send(400, _err("BAD_JSON", f"invalid JSON body: {exc}"))
                return None
            if not isinstance(data, dict):
                self._send(400, _err("BAD_JSON", "JSON body must be an object"))
                return None
            return data

        @staticmethod
        def _source(data: dict) -> str | None:
            src = data.get("source")
            return src if isinstance(src, str) else None

        def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def do_GET(self) -> None:
            from pathlib import Path
            ide_dir = Path(__file__).resolve().parent
            repo_dir = ide_dir.parent
            route = self.path.split("?", 1)[0]
            if route == "/health":
                self._send(200, {"ok": True, "version": __version__, "loopback": True})
            elif route == "/api/lsp/capabilities":
                self._send(200, {"capabilities": {"textDocumentSync": 1},
                                 "serverInfo": {"name": "whisper-lsp", "version": __version__}})
            elif route == "/api/examples":
                ex_dir = repo_dir / "examples"
                items = []
                if ex_dir.is_dir():
                    for p in sorted(ex_dir.glob("*.wh")):
                        try:
                            items.append({"name": p.name, "source": p.read_text(encoding="utf-8", errors="replace")})
                        except OSError:
                            pass
                self._send(200, {"ok": True, "examples": items})
            elif route == "/api/doctor":
                import shutil, subprocess, urllib.request
                rustc = shutil.which("rustc")
                rustc_ver = subprocess.run([rustc, "--version"], capture_output=True, text=True).stdout.strip() if rustc else "not found"
                atlas_ok = False
                try:
                    with urllib.request.urlopen("http://127.0.0.1:11435/health", timeout=1.0) as r:
                        atlas_ok = (r.status == 200)
                except Exception:
                    pass
                self._send(200, {
                    "ok": True,
                    "whisper": __version__,
                    "python": sys.version.split()[0],
                    "rustc": rustc_ver,
                    "atlas_online": atlas_ok,
                })
            elif route in ("/", "/studio", "/ide", "/ide/", "/ide/index.html", "/index.html"):
                target = ide_dir / ("studio.html" if (ide_dir / "studio.html").is_file() else "index.html")
                self._send_bytes(200, "text/html; charset=utf-8", target.read_bytes())
            elif route.startswith("/js/") or route.startswith("/ide/js/"):
                rel = route.split("/js/", 1)[1]
                p = (ide_dir / "js" / rel).resolve()
                if p.is_file() and str(p).startswith(str((ide_dir / "js").resolve())):
                    self._send_bytes(200, "application/javascript; charset=utf-8", p.read_bytes())
                else:
                    self._send(404, _err("NOT_FOUND", f"no asset {route}"))
            else:
                self._send(404, _err("NOT_FOUND", f"no route {route}"))

        def do_POST(self) -> None:
            route = self.path.split("?", 1)[0]
            data = self._read_json()
            if data is None:
                return
            if route == "/api/debug":
                try:
                    snapshot = debugger.handle(data)
                except (ValueError, SyntaxError, KeyError) as exc:
                    return self._send(400, _err("DEBUG_REQUEST_FAILED", str(exc)))
                self._send(200, snapshot)
            elif route == "/api/check":
                source = self._source(data)
                if source is None:
                    return self._send(400, _err("BAD_REQUEST", "source (string) is required"))
                errors = check_source(source)
                self._send(200, {"ok": not errors, "errors": errors})
            elif route == "/api/run":
                source = self._source(data)
                if source is None:
                    return self._send(400, _err("BAD_REQUEST", "source (string) is required"))
                from whisper_lang.cli.main import _needs_full_runtime
                if _needs_full_runtime(source):
                    from whisper_lang.vm.full_runtime import WhisperRuntimeError, run_whisper_program
                    try:
                        ret, printed, _env = run_whisper_program(source, call_main=True, capture_stdout=True)
                        if ret is not None and ret != 0 and not printed:
                            printed = [str(ret)]
                        self._send(200, {"ok": True, "output": printed, "error": None})
                    except WhisperRuntimeError as exc:
                        self._send(200, {"ok": False, "output": [], "error": str(exc)})
                    return
                try:
                    out, _env = run_source(source)
                except WhisperCLIError as exc:
                    self._send(200, {"ok": False, "output": [], "error": str(exc)})
                    return
                self._send(200, {"ok": True, "output": out, "error": None})
            elif route == "/api/build-native":
                import subprocess, tempfile
                from pathlib import Path
                from whisper_lang.codegen.native_compiler import build_native_exe
                source = self._source(data)
                if source is None:
                    return self._send(400, _err("BAD_REQUEST", "source (string) is required"))
                try:
                    with tempfile.TemporaryDirectory(prefix="wh_ide_exe_") as td:
                        src_p = Path(td) / "app.wh"
                        exe_p = Path(td) / "app.exe"
                        src_p.write_text(source, encoding="utf-8")
                        built = build_native_exe(src_p, exe_p, release=True)
                        size_kb = round(built.stat().st_size / 1024.0, 1)
                        run = subprocess.run([str(built)], cwd=td, capture_output=True, text=True, timeout=15)
                        self._send(200, {
                            "ok": run.returncode == 0,
                            "size_kb": size_kb,
                            "output": run.stdout.splitlines(),
                            "error": run.stderr.strip() or None,
                        })
                except Exception as exc:
                    self._send(200, {"ok": False, "size_kb": 0, "output": [], "error": str(exc)})
                return
            elif route == "/api/save":
                from pathlib import Path
                name = str(data.get("name") or "").strip()
                source = self._source(data)
                if not name or source is None:
                    return self._send(400, _err("BAD_REQUEST", "name and source are required"))
                safe_name = Path(name).name
                if not safe_name.endswith(".wh"):
                    safe_name += ".wh"
                dest = Path(__file__).resolve().parent.parent / "examples" / safe_name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(source, encoding="utf-8")
                self._send(200, {"ok": True, "name": safe_name, "path": str(dest)})
                return
            elif route == "/api/atlas/models":
                import urllib.request
                try:
                    with urllib.request.urlopen("http://127.0.0.1:11435/v1/atlas/models", timeout=3) as r:
                        self._send(200, json.loads(r.read().decode("utf-8")))
                except Exception as exc:
                    self._send(200, {"models": [], "error": str(exc)})
                return
            elif route == "/api/atlas/ask":
                import urllib.request
                prompt = str(data.get("prompt") or "").strip()
                model = str(data.get("model") or "qwen3.5-9b-ud-q4-k-xl")
                code_ctx = str(data.get("code") or "")
                if not prompt:
                    return self._send(400, _err("BAD_REQUEST", "prompt is required"))
                sys_msg = (
                    "You are the Whisper IDE AI Assistant. Whisper (.wh) uses clean Python-like syntax "
                    "(fun/fn, let, var, type, if/elif/else, for i in 1..n:, pyimport, import json, print). "
                    "When asked to write or fix code, return concise, runnable Whisper (.wh) code."
                )
                user_msg = prompt if not code_ctx else f"{prompt}\n\nCurrent file:\n```whisper\n{code_ctx[:4000]}\n```"
                payload = json.dumps({
                    "model": model,
                    "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                    "max_tokens": 768,
                    "temperature": 0.2,
                }).encode("utf-8")
                req = urllib.request.Request(
                    "http://127.0.0.1:11435/v1/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=120) as r:
                        res = json.loads(r.read().decode("utf-8"))
                        msg = res.get("choices", [{}])[0].get("message", {})
                        text = msg.get("content") or msg.get("reasoning_content") or ""
                        self._send(200, {"ok": True, "reply": text, "model": model})
                except Exception as exc:
                    self._send(200, {"ok": False, "reply": "", "error": str(exc)})
                return
            elif route == "/api/build":
                source = self._source(data)
                if source is None:
                    return self._send(400, _err("BAD_REQUEST", "source (string) is required"))
                try:
                    artifact = transpile(source)
                except WhisperCLIError as exc:
                    self._send(200, {"ok": False, "artifact": None, "error": str(exc)})
                    return
                self._send(200, {"ok": True, "artifact": artifact, "error": None})
            elif route == "/api/format":
                source = self._source(data)
                if source is None:
                    return self._send(400, _err("BAD_REQUEST", "source (string) is required"))
                self._send(200, {"ok": True, "formatted": format_source(source)})
            elif route == "/api/lint":
                source = self._source(data)
                if source is None:
                    return self._send(400, _err("BAD_REQUEST", "source (string) is required"))
                findings = lint_source(source)
                self._send(200, {"ok": not any(s == "error" for s, _ in findings),
                                 "findings": [{"severity": s, "message": m} for s, m in findings]})
            elif route == "/api/apex/chat":
                if apex_provider is None:
                    self._send(503, _err("APEX_NOT_CONFIGURED",
                                         "APEX bridge provider is not configured on this server"))
                    return
                raw_messages = data.get("messages")
                if not isinstance(raw_messages, list) or not raw_messages:
                    return self._send(400, _err("BAD_REQUEST", "messages (non-empty list) is required"))
                from types import SimpleNamespace
                messages = [SimpleNamespace(role=str(m.get("role", "user")),
                                            content=str(m.get("content", "")))
                            for m in raw_messages if isinstance(m, dict)]
                try:
                    resp = apex_provider.generate(apex_model, messages,
                                                  temperature=float(data.get("temperature", 0.2)),
                                                  max_tokens=int(data.get("max_tokens", 1024)))
                except Exception as exc:  # provider failure surfaces typed, never fabricated
                    self._send(502, _err("APEX_PROVIDER_ERROR", f"{type(exc).__name__}: {exc}"))
                    return
                self._send(200, {"content": resp.content, "provider": apex_provider.name,
                                 "model": apex_model})
            else:
                self._send(404, _err("NOT_FOUND", f"no route {route}"))

    return Handler


def create_server(host: str = "127.0.0.1", port: int = 0, *, apex_provider=None,
                  apex_model: str = "apex-default", max_body: int = MAX_BODY) -> ThreadingHTTPServer:
    handler = make_handler(apex_provider=apex_provider, apex_model=apex_model, max_body=max_body)
    class DebugHTTPServer(ThreadingHTTPServer):
        def server_close(self):
            try:
                handler.debug_bridge.close()
            finally:
                super().server_close()

    return DebugHTTPServer((host, port), handler)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Whisper IDE local backend server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0)
    args = ap.parse_args(list(sys.argv[1:] if argv is None else argv))
    server = create_server(args.host, args.port)
    print(f"whisper-ide-backend listening on http://{args.host}:{server.server_address[1]}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
