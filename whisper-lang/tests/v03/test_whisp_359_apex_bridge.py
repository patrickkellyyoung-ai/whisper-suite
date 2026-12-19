"""WHISP-359: real HTTP and fail-closed tests for the std.apex bridge."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.apex_bridge import ApexBridge, Err, Ok
from whisper_lang.stdlib.registry_v2 import StdlibRegistryV2
from whisper_lang.vm.full_runtime import run_whisper_program

PASS_TOKEN = "WHISP-359 PASS"


class StudioHandler(BaseHTTPRequestHandler):
    requests: list[tuple[str, str, dict, str | None]] = []

    def log_message(self, *_args) -> None:
        pass

    def _send(self, status: int, data: object) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        StudioHandler.requests.append(("GET", self.path, {}, self.headers.get("Authorization")))
        if self.path == "/api/apex/status":
            self._send(200, {"online": True, "version": "test-studio"})
        elif self.path == "/api/apex/personas":
            self._send(200, {"personas": [{"id": "reviewer", "name": "Code Reviewer"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        StudioHandler.requests.append(("POST", self.path, payload, self.headers.get("Authorization")))
        if self.path != "/api/apex/tasks/run":
            self._send(404, {"error": "not found"})
        elif payload.get("approval_token") != "permit-123":
            self._send(403, {"error": "approval denied"})
        else:
            self._send(200, {"accepted": True, "task": payload["task"], "run_id": "run-7"})


def test_apex_bridge_live_offline_authorization_and_whisper_import() -> None:
    StudioHandler.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), StudioHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    bridge = ApexBridge(f"http://127.0.0.1:{server.server_port}", token="permit-123")
    try:
        health = bridge.status()
        assert isinstance(health, Ok) and health.value["online"] is True
        people = bridge.personas()
        assert isinstance(people, Ok) and people.value[0]["id"] == "reviewer"

        before = len(StudioHandler.requests)
        denied = bridge.run_task("summarize", parameters={"doc": "readme"})
        assert isinstance(denied, Err) and denied.error.code == "APPROVAL_REQUIRED"
        assert len(StudioHandler.requests) == before, "unapproved calls must not reach the studio"

        completed = bridge.run_task("summarize", approved=True, parameters={"doc": "readme"})
        assert isinstance(completed, Ok) and completed.value["run_id"] == "run-7"
        method, route, payload, authorization = StudioHandler.requests[-1]
        assert (method, route, authorization) == (
            "POST", "/api/apex/tasks/run", "Bearer permit-123"
        )
        assert payload == {
            "task": "summarize", "parameters": {"doc": "readme"},
            "approval_token": "permit-123",
        }

        registry = StdlibRegistryV2()
        assert registry.resolve("std.apex_bridge").ApexBridge is ApexBridge
        _, _, env = run_whisper_program(
            'import std.apex_bridge as apex\nprint(apex.connect("http://127.0.0.1:1").status().is_err())',
            call_main=False,
        )
        assert env["apex"].ApexBridge is ApexBridge
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    offline = ApexBridge("http://127.0.0.1:1", timeout=0.15).status()
    assert isinstance(offline, Err) and offline.error.code == "OFFLINE"
    print(PASS_TOKEN)


def main() -> None:
    test_apex_bridge_live_offline_authorization_and_whisper_import()


if __name__ == "__main__":
    main()
