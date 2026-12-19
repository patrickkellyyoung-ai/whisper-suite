"""Live dashboard route and actual KV allocation telemetry tests."""
from __future__ import annotations

import http.client
import threading
from pathlib import Path
from types import SimpleNamespace

from atlas.api.app import UnifiedAtlasServer
from atlas.native.cutover.atlas_web_ui import telemetry_snapshot

ROOT = Path(__file__).resolve().parents[1]


class Runtime:
    def __init__(self, models=None):
        self._loaded = models or {}

    def hardware_snapshot(self):
        return {"selected_backend": "cpu-native", "last_tokens_per_sec": 12.5,
                "active_requests": 1, "total_requests": 7,
                "total_tokens_generated": 42, "uptime_s": 80.2,
                "cpu_count": 8, "gpus": []}


def get(address, path):
    conn = http.client.HTTPConnection(*address, timeout=10)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        return response.status, response.getheader("Content-Type"), response.read()
    finally:
        conn.close()


def test_live_ui_and_telemetry_routes():
    runtime = Runtime()
    server = UnifiedAtlasServer(("127.0.0.1", 0), runtime, ROOT / "dashboard")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, content_type, page = get(server.server_address, "/ui")
        assert status == 200 and "text/html" in content_type
        assert b"Runtime pulse" in page and b"rate-chart" in page
        status, content_type, payload = get(server.server_address, "/ui/telemetry")
        assert status == 200 and "application/json" in content_type
        import json
        data = json.loads(payload)
        assert data["tok_s"] == 12.5
        assert data["kv_cache"]["status"] == "no_model_loaded"
        assert data["gpus"] == []
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=5)
        assert not thread.is_alive()


def test_telemetry_snapshot_aggregates_real_model_cache_readers():
    class Model:
        def kv_cache_snapshot(self):
            return {"status": "active", "active_requests": 2,
                    "allocated_bytes": 8192, "sequence_tokens": 32,
                    "context_limit": 2048}

    runtime = Runtime({"alpha": SimpleNamespace(alias="alpha", model=Model())})
    data = telemetry_snapshot(runtime)
    assert data["kv_cache"] == {
        "status": "active", "active_requests": 2, "allocated_bytes": 8192,
        "sequence_tokens": 32,
        "models": [{"status": "active", "active_requests": 2,
                    "allocated_bytes": 8192, "sequence_tokens": 32,
                    "context_limit": 2048, "model": "alpha"}],
    }


def test_torch_generation_reports_allocated_kv_then_releases_it():
    import torch
    from atlas.backends.torch_cuda_model import TorchCudaModel
    from atlas.sources.factory import open_tensor_source

    model_dir = ROOT / "fixtures" / "golden_llama_tiny" / "single_safetensors"
    with open_tensor_source(model_dir) as source:
        model = TorchCudaModel.from_source(source, device="cpu")
    stream = model.generate_stream([1, 12, 34], max_tokens=3, temperature=0.0)
    first = next(stream)
    snapshot = model.kv_cache_snapshot()
    assert isinstance(first, int)
    assert snapshot["status"] == "active"
    assert snapshot["active_requests"] == 1
    assert snapshot["allocated_bytes"] > 0
    assert snapshot["sequence_tokens"] == 3
    stream.close()
    assert model.kv_cache_snapshot() == {
        "status": "idle", "active_requests": 0, "allocated_bytes": 0,
        "sequence_tokens": 0, "context_limit": 256,
    }


def main() -> int:
    import pytest
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider", "-p", "no:tmpdir"])
    if result == 0:
        print("ATLAS3_182_R2_TESTS_OK")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
