"""SILICON-194: real device discovery and live unified-server HTTP routes."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
import urllib.error
import urllib.request

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.api import silicon_gpu_routes as routes
from atlas.api.app import AtlasRuntimeManager, UnifiedAtlasServer
from atlas.silicon.wgpu_driver import WgpuComputeDriver


@pytest.fixture
def server(tmp_path):
    runtime = AtlasRuntimeManager(tmp_path / "registry.db")
    host = UnifiedAtlasServer(("127.0.0.1", 0), runtime, ROOT / "dashboard")
    thread = threading.Thread(target=host.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{host.server_port}"
    finally:
        host.shutdown()
        host.server_close()
        thread.join(timeout=10)
        assert not thread.is_alive()


def fetch(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        assert response.status == 200
        assert response.headers.get_content_type() == "application/json"
        return json.load(response)


def test_gpu_http_matches_actual_driver_enumeration(server):
    actual = WgpuComputeDriver.list_adapters()
    assert actual, "acceptance needs live devices"
    payload = fetch(server + routes.GPU_PATH + "?refresh=1")
    assert payload["count"] == len(actual)
    assert [(item["index"], item["device"], item["backend_type"]) for item in payload["adapters"]] == [
        (item.index, item.device, item.backend_type) for item in actual
    ]
    assert any(item["vendor"] == "NVIDIA" for item in payload["adapters"])
    assert any("Intel" in item["device"] for item in payload["adapters"])
    print("HTTP live device discovery:", payload["adapters"])


def test_backend_http_runs_real_arithmetic_on_cpu_and_gpu(server):
    payload = fetch(server + routes.BACKEND_PATH)
    records = payload["backends"]
    assert payload["count"] == len(records)
    assert any(item["name"] == "cpu" for item in records)
    assert any(item["name"] == "wgpu" and item["api"] == "Vulkan" for item in records)
    assert any(item["name"] == "wgpu" and item["api"] == "D3D12" for item in records)
    assert all(item["compute_verified"] is True for item in records)
    assert not payload["errors"], payload["errors"]
    assert payload["status"] == "ok"
    print("HTTP live compute providers:", records)


@pytest.mark.parametrize("native", [False, True])
def test_failure_is_503_not_fake_success(server, monkeypatch, caplog, native):
    def fail():
        if native:
            import wgpu
            raise wgpu.GPUValidationError("device enumeration failed")
        raise RuntimeError("device enumeration failed")

    monkeypatch.setattr(WgpuComputeDriver, "list_adapters", fail)
    with pytest.raises(urllib.error.HTTPError) as exc:
        fetch(server + routes.GPU_PATH)
    assert exc.value.code == 503
    data = json.load(exc.value)
    assert data["error"]["code"] == "silicon_discovery_failed"
    assert "device enumeration failed" in data["error"]["message"]
    assert "Silicon discovery failed" in caplog.text


def test_existing_health_and_unknown_routes_preserved(server):
    assert fetch(server + "/health")["status"] == "ok"
    assert routes.handle_silicon_gpu_route("/unknown") is None
    with pytest.raises(urllib.error.HTTPError) as exc:
        fetch(server + "/v1/silicon/unknown")
    assert exc.value.code == 404
