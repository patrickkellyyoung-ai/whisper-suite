"""APEX-015: acceptance test for AtlasResourceCoordinator.

Acceptance test: pytest tests/test_apex_015_atlas_resources.py blocks
dispatch to unavailable models with clear diagnostics.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from apex.providers.atlas_resources import (
    AtlasResourceCoordinator,
    ResourceError,
)


def _start_server(handler):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


class _HardwareHandler(BaseHTTPRequestHandler):
    def log_message(self, _format, *_args):
        pass

    def do_GET(self):
        if not self.path.startswith("/v1/atlas/hardware"):
            self.send_error(404)
            return
        body = json.dumps({
            "vram_total_mb": 8192,
            "vram_used_mb": 4096,
            "load": 0.1,
            "models": [
                {"id": "llama-3-8b", "available": True, "status": "ok"},
                {"id": "broken-model", "available": False, "status": "error"},
            ],
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def test_hardware_status_parses():
    server, thread = _start_server(_HardwareHandler)
    try:
        coord = AtlasResourceCoordinator(f"http://127.0.0.1:{server.server_port}", timeout_s=2)
        status = coord.hardware_status()
        assert status["vram_total_mb"] == 8192
        assert status["load"] == 0.1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_vram_utilization_and_load():
    server, thread = _start_server(_HardwareHandler)
    try:
        coord = AtlasResourceCoordinator(f"http://127.0.0.1:{server.server_port}", timeout_s=2)
        status = coord.hardware_status()
        util = coord.vram_utilization(status)
        assert abs(util - 0.5) < 1e-9
        assert coord.load(status) == 0.1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_can_dispatch_blocks_unavailable_model():
    server, thread = _start_server(_HardwareHandler)
    try:
        coord = AtlasResourceCoordinator(f"http://127.0.0.1:{server.server_port}", timeout_s=2)
        allowed, reason = coord.can_dispatch("broken-model")
        assert allowed is False
        assert "not available" in reason
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_can_dispatch_allows_available_model():
    server, thread = _start_server(_HardwareHandler)
    try:
        coord = AtlasResourceCoordinator(f"http://127.0.0.1:{server.server_port}", timeout_s=2)
        allowed, reason = coord.can_dispatch("llama-3-8b")
        assert allowed is True
        assert reason == "ok"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_can_dispatch_blocks_overloaded_hardware():
    class _BusyHandler(_HardwareHandler):
        def do_GET(self):
            body = json.dumps({
                "vram_total_mb": 1000,
                "vram_used_mb": 990,
                "load": 0.99,
                "models": [{"id": "m", "available": True}],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server, thread = _start_server(_BusyHandler)
    try:
        coord = AtlasResourceCoordinator(f"http://127.0.0.1:{server.server_port}", timeout_s=2)
        allowed, reason = coord.can_dispatch("m")
        assert allowed is False
        assert "VRAM" in reason or "load" in reason
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_unreachable_endpoint_raises():
    coord = AtlasResourceCoordinator("http://127.0.0.1:1", timeout_s=0.5)
    with pytest.raises(ResourceError):
        coord.hardware_status()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
