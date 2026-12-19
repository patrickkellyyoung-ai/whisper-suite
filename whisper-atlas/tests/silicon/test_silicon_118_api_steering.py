"""Real unified-server HTTP requests that change the next GPU hook execution."""
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import torch

from atlas.api.app import AtlasRuntimeManager, UnifiedAtlasServer
from atlas.silicon.api_steering import STEERING_PATH, SteeringController

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def live_server(tmp_path):
    assert torch.cuda.is_available(), "live CUDA required"
    controller = SteeringController()
    direction = torch.linspace(-1., 1., 37, device="cuda:0")
    controller.register(2, direction, strength=.25)
    runtime = AtlasRuntimeManager(tmp_path / "registry.db")
    runtime.silicon_steering = controller
    server = UnifiedAtlasServer(("127.0.0.1", 0), runtime, ROOT / "dashboard")
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", runtime, controller, direction
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
        assert not thread.is_alive()


def request(base, body=None, *, path=STEERING_PATH, raw=None):
    data = raw if raw is not None else None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        response = opener.open(req, timeout=15)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        return response.status, json.load(response)


def test_http_slider_updates_actual_cuda_block_and_toggle_restores_strength(live_server):
    base, _, controller, direction = live_server
    status, payload = request(base)
    assert status == 200 and payload["layers"][0]["layer"] == 2
    block = torch.nn.Identity()
    values = torch.ones((3, 37), device="cuda:0")
    with torch.inference_mode(), controller.steering.attach(block, 2):
        torch.testing.assert_close(block(values), values + .25 * direction)
        status, state = request(base, {"layer": 2, "strength": -1.5})
        assert status == 200 and state["strength"] == -1.5
        torch.testing.assert_close(block(values), values - 1.5 * direction)
        assert request(base, {"layer": 2, "enabled": False})[0] == 200
        torch.testing.assert_close(block(values), values, atol=0, rtol=0)
        # Slider changes while disabled must not accidentally enable the hook.
        assert request(base, {"layer": 2, "strength": .75})[0] == 200
        torch.testing.assert_close(block(values), values, atol=0, rtol=0)
        assert request(base, {"layer": 2, "enabled": True})[0] == 200
        torch.testing.assert_close(block(values), values + .75 * direction)
    print("LIVE_HTTP_STEERING_OK negative_strength=True disabled_identity=True reenabled_strength=0.75")


def test_invalid_requests_preserve_last_valid_live_state(live_server):
    base, _, controller, direction = live_server
    for body, expected in (({"layer": 99, "strength": 1.}, 404),
                           ({"layer": True, "strength": 1.}, 400),
                           ({"layer": 2, "strength": float("nan")}, 400),
                           ({"layer": 2, "strength": 2., "enabled": "yes"}, 400),
                           ({"layer": 2, "direction": [1., 2.]}, 400),
                           ({"layer": 2}, 400)):
        status, error = request(base, body)
        assert status == expected and "error" in error
    assert request(base, raw=b"{broken")[0] == 400
    assert request(base, raw=b" " * 4097)[0] == 413
    assert request(base)[1]["layers"][0]["strength"] == .25
    values = torch.ones((2, 37), device="cuda:0")
    torch.testing.assert_close(controller.steering.apply(2, values), values + .25 * direction)


def test_unbound_runtime_reports_unavailable_and_health_is_preserved(live_server):
    base, runtime, _, _ = live_server
    runtime.silicon_steering = None
    for body in (None, {"layer": 2, "strength": 1.}):
        status, payload = request(base, body)
        assert status == 503 and payload["error"]["code"] == "steering_unavailable"
    status, payload = request(base, path="/health")
    assert status == 200 and payload["status"] == "ok"
