"""Tests for APEX-012: ATLAS model discovery & live registry sync."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from apex.contracts import ApexError
from apex.providers.atlas_discovery import AtlasModelDiscovery


def _make_server(state: dict):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            if self.path == "/v1/atlas/models":
                body = json.dumps({"models": state["models"]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_discovery_tracks_additions_changes_and_removals():
    state = {
        "models": [
            {
                "alias": "qwen2.5-0.5b",
                "model_id": "mdl_1",
                "format": "safetensors_dir",
                "size_bytes": 992_000_000,
                "available": True,
                "loaded": False,
            }
        ]
    }
    srv, base = _make_server(state)
    try:
        disc = AtlasModelDiscovery(base_url=base)
        d1 = disc.refresh()
        assert d1.added == ["qwen2.5-0.5b"]
        assert d1.removed == []
        assert d1.total == 1
        m = disc.get_model("qwen2.5-0.5b")
        assert m is not None and m.capabilities.is_local and m.capabilities.supports_tools

        # Simulate adding gemma-4 and loading qwen2.5-0.5b
        state["models"][0]["loaded"] = True
        state["models"][0]["device"] = "cuda:0"
        state["models"].append({
            "alias": "gemma-4-26B-A4B",
            "model_id": "mdl_2",
            "format": "gguf",
            "size_bytes": 14_000_000_000,
            "available": True,
            "loaded": False,
        })
        d2 = disc.refresh()
        assert d2.added == ["gemma-4-26B-A4B"]
        assert d2.changed == ["qwen2.5-0.5b"]
        assert disc.get_model("gemma-4-26B-A4B").capabilities.supports_vision is True

        # Simulate unregistering qwen2.5-0.5b
        state["models"] = [state["models"][1]]
        d3 = disc.refresh()
        assert d3.removed == ["qwen2.5-0.5b"]
        assert [x.alias for x in disc.list_models()] == ["gemma-4-26B-A4B"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_unreachable_atlas_raises_recoverable_apex_error():
    disc = AtlasModelDiscovery(base_url="http://127.0.0.1:1", timeout_s=0.5)
    with pytest.raises(ApexError) as ei:
        disc.refresh()
    assert ei.value.code == "ATLAS_UNREACHABLE"
    assert ei.value.recoverable is True
