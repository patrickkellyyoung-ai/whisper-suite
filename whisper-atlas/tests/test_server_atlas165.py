# ATLAS-165: local HTTP server tests.
#
# Proves over real HTTP (127.0.0.1, ephemeral port): /health and /ready
# reflect the live RuntimeState (interfaces enum via provider flips
# INITIALIZING -> READY; lifecycle object integration), /metrics renders
# Prometheus gauges/counters/provider extras, unknown routes 404,
# non-GET methods 405, and over-cap bodies 413 - plus the loopback-only
# default bind.
#
# Run: python tests/test_server_atlas165.py
from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.api.server import DEFAULT_HOST, create_server  # noqa: E402
from atlas.interfaces import RuntimeState  # noqa: E402
from atlas.lifecycle import RuntimeState as LifecycleState  # noqa: E402


def request(base: str, path: str, method: str = "GET", body: bytes = b""):
    req = urllib.request.Request(base + path, data=body if method != "GET" else None,
                                   method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.headers.get_content_type(), resp.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.headers.get_content_type(), exc.read().decode()


def start(server):
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    return thread


# --------------------------------------------------------------------------
def test_health_ready_reflect_live_enum_state():
    holder = {"state": RuntimeState.INITIALIZING}
    server = create_server(runtime_state=lambda: holder["state"])
    assert server.server_address[0] == "127.0.0.1", "default bind must be loopback"
    assert DEFAULT_HOST == "127.0.0.1"
    base = f"http://127.0.0.1:{server.server_address[1]}"
    thread = start(server)
    try:
        status, ctype, body = request(base, "/health")
        data = json.loads(body)
        assert status == 200 and ctype == "application/json"
        assert data["state"] == "INITIALIZING" and data["ready"] is False and data["status"] == "ok", data

        status, _, body = request(base, "/ready")
        assert status == 503 and json.loads(body) == {"ready": False, "state": "INITIALIZING"}

        holder["state"] = RuntimeState.READY  # live transition must be reflected
        status, _, body = request(base, "/ready")
        assert status == 200 and json.loads(body)["ready"] is True
        _, _, body = request(base, "/health")
        assert json.loads(body)["state"] == "READY"

        holder["state"] = RuntimeState.FAILED
        _, _, body = request(base, "/health")
        data = json.loads(body)
        assert data["status"] == "degraded" and data["state"] == "FAILED"
        status, _, _ = request(base, "/ready")
        assert status == 503
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=5)


# --------------------------------------------------------------------------
def test_lifecycle_object_state_integration():
    lifecycle = LifecycleState()
    server = create_server(runtime_state=lifecycle)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    thread = start(server)
    try:
        _, _, body = request(base, "/health")
        assert json.loads(body)["state"] == "CREATED"
        lifecycle.initialize(); lifecycle.ready()
        status, _, body = request(base, "/ready")
        assert status == 200 and json.loads(body)["state"] == "READY"
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=5)


# --------------------------------------------------------------------------
def test_metrics_counters_and_provider():
    server = create_server(runtime_state=RuntimeState.READY,
                           metrics_provider=lambda: {"atlas_custom_gauge": 7.5, "bad name!": 1})
    base = f"http://127.0.0.1:{server.server_address[1]}"
    thread = start(server)
    try:
        request(base, "/health")
        request(base, "/ready")
        request(base, "/nope")  # 404 counts too
        status, ctype, body = request(base, "/metrics")
        assert status == 200 and "text/plain" in ctype
        assert "atlas_up 1" in body
        assert "atlas_ready 1" in body
        assert 'atlas_requests_total{route="/health",status="200"} 1' in body
        assert 'atlas_requests_total{route="/ready",status="200"} 1' in body
        assert 'atlas_requests_total{route="/nope",status="404"} 1' in body
        assert "atlas_custom_gauge 7.5" in body
        assert "bad name!" not in body.splitlines() or "bad name! 1" not in body
        assert "atlas_uptime_seconds" in body

        status, _, body = request(base, "/missing")
        assert status == 404 and json.loads(body)["error"] == "not_found"
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=5)


# --------------------------------------------------------------------------
def test_method_and_body_cap_enforcement():
    server = create_server(runtime_state=RuntimeState.READY, max_body_bytes=16)
    base = f"http://127.0.0.1:{server.server_address[1]}"
    thread = start(server)
    try:
        status, _, body = request(base, "/health", method="POST", body=b"{}")
        assert status == 405 and json.loads(body)["error"] == "method_not_allowed"

        status, _, body = request(base, "/anything", method="POST", body=b"x" * 100)
        assert status == 413, (status, body)
        data = json.loads(body)
        assert data["error"] == "payload_too_large" and data["limit_bytes"] == 16

        status, _, _ = request(base, "/health", method="DELETE")
        assert status == 405

        # HEAD mirrors GET headers without a body.
        req = urllib.request.Request(base + "/health", method="HEAD")
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200 and resp.read() == b""
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=5)


test_health_ready_reflect_live_enum_state()
test_lifecycle_object_state_integration()
test_metrics_counters_and_provider()
test_method_and_body_cap_enforcement()

print("ATLAS-165 PASS: loopback HTTP server; /health+/ready track live RuntimeState; /metrics counters; 404/405/413 enforced")
print("ATLAS165_HTTP_SERVER_OK")
