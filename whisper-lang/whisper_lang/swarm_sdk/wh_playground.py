"""Local `.wh` playground server (WHISP2-104-R2).

Serves a single page and a JSON API that runs Whisper Lang source through the real
CLI in a time-limited subprocess:

  GET  /         the playground page (plain HTML with a source box)
  GET  /health   {"status": "ok"}
  POST /run      body {"source": "..."} -> {"ok", "exit_code", "stdout", "timed_out",
                 "truncated", "error"}

Safety limits: the server binds only to 127.0.0.1 or localhost (other hosts are
refused at construction), source is capped at MAX_SOURCE_BYTES (413 above that),
each run is killed after the timeout, and captured output is capped at
MAX_OUTPUT_BYTES. Programs run as the local user, so this is a development tool for
your own machine, not a public service.

Run `python -I wh_playground.py` for the self-check, which starts a server on an
ephemeral port, exercises each route, and prints WHISP2_104_OK.
"""
from __future__ import annotations

import html
import json
import os
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

PASS_TOKEN = "WHISP2_104_OK"
PROJECT_ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang")
ALLOWED_HOSTS = {"127.0.0.1", "localhost"}
MAX_SOURCE_BYTES = 32_000
MAX_OUTPUT_BYTES = 64_000
DEFAULT_TIMEOUT = 10.0

_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Whisper Lang local playground</title>
<style>
 body { font-family: system-ui, sans-serif; margin: 16px; background: #fff; color: #111; }
 textarea { width: 100%; height: 320px; font-family: Consolas, monospace; font-size: 14px; box-sizing: border-box; }
 pre { background: #f4f4f4; padding: 12px; white-space: pre-wrap; min-height: 4em; }
 button { padding: 8px 16px; font-size: 15px; }
 @media (prefers-color-scheme: dark) {
  body { background: #151515; color: #eee; }
  textarea, pre { background: #222; color: #eee; }
 }
</style></head>
<body>
<h1>Whisper Lang local playground</h1>
<textarea id="src">fn main() -> i32:
    print("hello from .wh")
    return 0
</textarea>
<p><button id="run">Run</button></p>
<pre id="out"></pre>
<script>
document.getElementById("run").addEventListener("click", async () => {
  const out = document.getElementById("out");
  out.textContent = "running...";
  try {
    const res = await fetch("/run", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({source: document.getElementById("src").value})});
    const data = await res.json();
    out.textContent = data.timed_out ? "timed out" : (data.stdout || data.error || "(no output)");
  } catch (err) {
    out.textContent = "request failed: " + err;
  }
});
</script>
</body></html>
"""


class PlaygroundError(ValueError):
    """Raised for unsafe server configuration or unusable input."""


def run_source(source: str, timeout: float = DEFAULT_TIMEOUT, project_root: Path = PROJECT_ROOT) -> dict:
    """Run `.wh` source in a subprocess; never raises for program failures."""
    if not isinstance(source, str):
        return {"ok": False, "exit_code": None, "stdout": "", "timed_out": False,
                "truncated": False, "error": "source must be text"}
    if len(source.encode("utf-8")) > MAX_SOURCE_BYTES:
        return {"ok": False, "exit_code": None, "stdout": "", "timed_out": False,
                "truncated": False, "error": "source is too large"}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = Path(tmp) / "playground.wh"
        path.write_text(source, encoding="utf-8")
        try:
            run = subprocess.run(
                [sys.executable, "-m", "whisper_lang.cli.main", "run", str(path)],
                cwd=str(project_root), capture_output=True, text=True,
                timeout=timeout, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            partial = (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            text, truncated = _cap(partial)
            return {"ok": False, "exit_code": None, "stdout": text, "timed_out": True,
                    "truncated": truncated, "error": f"stopped after {timeout} seconds"}
    text, truncated = _cap(run.stdout + run.stderr)
    return {"ok": run.returncode == 0, "exit_code": run.returncode, "stdout": text,
            "timed_out": False, "truncated": truncated,
            "error": None if run.returncode == 0 else "program exited with an error"}


def _cap(text: str) -> tuple[str, bool]:
    raw = text.encode("utf-8")
    if len(raw) <= MAX_OUTPUT_BYTES:
        return text, False
    return raw[:MAX_OUTPUT_BYTES].decode("utf-8", "ignore") + "\n[output truncated]", True


class _Handler(BaseHTTPRequestHandler):
    server_version = "WhPlayground/1.0"
    timeout_seconds = DEFAULT_TIMEOUT

    def log_message(self, format, *args):  # keep test output quiet
        return

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        if self.path == "/":
            self._send(200, _PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/health":
            self._json(200, {"status": "ok"})
        elif self.path == "/run":
            self._json(405, {"error": "use POST"})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/run":
            self._json(404, {"error": "not found"})
            return
        length_header = self.headers.get("Content-Length")
        if length_header is None or not length_header.isdigit():
            self._json(411, {"error": "Content-Length is required"})
            return
        length = int(length_header)
        if length > MAX_SOURCE_BYTES + 512:
            self._json(413, {"error": "request body is too large"})
            return
        raw = self.rfile.read(length)
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json(400, {"error": "body must be JSON"})
            return
        if not isinstance(body, dict) or not isinstance(body.get("source"), str):
            self._json(400, {"error": "body must be an object with a source string"})
            return
        result = run_source(body["source"], timeout=self.timeout_seconds)
        self._json(200, result)


def make_server(host: str = "127.0.0.1", port: int = 0, timeout: float = DEFAULT_TIMEOUT) -> ThreadingHTTPServer:
    if host not in ALLOWED_HOSTS:
        raise PlaygroundError("the playground only binds to 127.0.0.1 or localhost")
    handler = type("PlaygroundHandler", (_Handler,), {"timeout_seconds": timeout})
    return ThreadingHTTPServer((host, port), handler)


def serve_in_thread(server: ThreadingHTTPServer) -> threading.Thread:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread


def _request(url: str, data: Optional[bytes] = None, method: str = "GET",
             headers: Optional[dict] = None) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _self_check() -> None:
    server = make_server(port=0, timeout=3.0)
    serve_in_thread(server)
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        status, body = _request(base + "/health")
        assert status == 200 and json.loads(body) == {"status": "ok"}
        status, body = _request(base + "/")
        assert status == 200 and b"Whisper Lang local playground" in body
        program = json.dumps({"source": "fn main() -> i32:\n    print(\"playground ok\")\n    return 0\n"})
        status, body = _request(base + "/run", program.encode("utf-8"), "POST",
                                {"Content-Type": "application/json"})
        result = json.loads(body)
        assert status == 200 and result["ok"] is True and "playground ok" in result["stdout"], result
        status, body = _request(base + "/run", b"{not json", "POST", {"Content-Type": "application/json"})
        assert status == 400
    finally:
        server.shutdown()
        server.server_close()
    print(PASS_TOKEN + ": local playground served the page, health, and a live .wh run")


def main(argv: Optional[list[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        _self_check()
        return 0
    if args[0] == "serve":
        port = int(args[1]) if len(args) > 1 else 8765
        server = make_server(port=port)
        print(f"serving on http://127.0.0.1:{server.server_port}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0
    raise SystemExit("usage: wh_playground.py [serve [PORT]]")


if __name__ == "__main__":
    raise SystemExit(main())
