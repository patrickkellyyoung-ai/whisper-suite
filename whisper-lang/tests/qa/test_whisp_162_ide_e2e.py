"""WHISP-162: Whisper IDE end-to-end project build/test/debug QA."""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ide.debug_bridge import DebuggerBridge
from ide.server import make_handler


def _req(base_url: str, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_ide_e2e_build_run_debug() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. Health check
        status, health = _req(base_url, "GET", "/health")
        assert status == 200 and health.get("ok") is True and health.get("loopback") is True, health

        valid_src = (
            "let x = 10\n"
            "let y = 32\n"
            "print(x + y)\n"
        )

        # 2. Check valid & invalid source
        status, chk = _req(base_url, "POST", "/api/check", {"source": valid_src})
        assert status == 200 and chk.get("ok") is True and chk.get("errors") == [], chk

        status, bad_chk = _req(base_url, "POST", "/api/check", {"source": "let x ="})
        assert status == 200 and bad_chk.get("ok") is False and len(bad_chk.get("errors", [])) > 0, bad_chk

        # 3. Build artifact
        status, bld = _req(base_url, "POST", "/api/build", {"source": valid_src})
        assert status == 200 and bld.get("ok") is True and isinstance(bld.get("artifact"), str) and len(bld["artifact"]) > 0, bld

        # 4. Run program
        status, run_res = _req(base_url, "POST", "/api/run", {"source": valid_src})
        assert status == 200 and run_res.get("ok") is True, run_res
        assert any("42" in str(line) for line in run_res.get("output", [])), run_res

        # 5. Format & Lint
        status, fmt = _req(base_url, "POST", "/api/format", {"source": valid_src})
        assert status == 200 and fmt.get("ok") is True and "let x" in fmt.get("formatted", ""), fmt

        status, lnt = _req(base_url, "POST", "/api/lint", {"source": valid_src})
        assert status == 200 and lnt.get("ok") is True and isinstance(lnt.get("findings"), list), lnt

        # 6. LSP capabilities
        status, caps = _req(base_url, "GET", "/api/lsp/capabilities")
        assert status == 200 and "capabilities" in caps, caps

        # 7. DebuggerBridge end-to-end: breakpoint -> pause -> continue -> finish
        debug_src = (
            "fn main():\n"
            "    let a = 15\n"
            "    let b = 27\n"
            "    a += b\n"
            "    return a\n"
        )
        bridge = DebuggerBridge()
        snap = bridge.handle({"action": "start", "source": debug_src, "entry": "main", "breakpoints": [2]})
        sid = snap["session"]

        deadline = time.time() + 3.0
        while time.time() < deadline:
            cur = bridge.handle({"action": "status", "session": sid})
            if cur["state"] == "paused":
                break
            time.sleep(0.02)
        cur = bridge.handle({"action": "status", "session": sid})
        assert cur["state"] == "paused", cur

        bridge.handle({"action": "continue", "session": sid})
        deadline = time.time() + 3.0
        while time.time() < deadline:
            cur = bridge.handle({"action": "status", "session": sid})
            if cur["state"] in ("finished", "stopped", "failed"):
                break
            time.sleep(0.02)
        cur = bridge.handle({"action": "status", "session": sid})
        assert cur["state"] == "finished", cur
        bridge.close()
    finally:
        server.shutdown()
        server.server_close()


def main() -> int:
    test_ide_e2e_build_run_debug()
    print("WHISP-162 PASS: Whisper IDE build/run/check/format/lint/LSP/debug E2E verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
