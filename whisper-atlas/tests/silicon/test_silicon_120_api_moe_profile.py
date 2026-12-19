"""Live unified HTTP activity/pruning requests backed by real CUDA routing."""
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import torch

from atlas.api.app import AtlasRuntimeManager, UnifiedAtlasServer
from atlas.silicon.api_moe_profile import PROFILE_PATH, MoeProfileController
from atlas.silicon.kernels.moe_router_cu import topk_softmax
from atlas.silicon.moe_pruner import ExpertActivityProfiler, PruningPlan, prune_expert_tensor

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def live_server(tmp_path):
    assert torch.cuda.is_available(), "live CUDA required"
    profiler = ExpertActivityProfiler(8)
    weights, ids = topk_softmax(torch.arange(7 * 8, device="cuda", dtype=torch.float32).reshape(7, 8), 2)
    profiler.record(ids, weights)
    controller = MoeProfileController()
    controller.register(3, profiler)
    runtime = AtlasRuntimeManager(tmp_path / "registry.db")
    runtime.silicon_moe_profile = controller
    server = UnifiedAtlasServer(("127.0.0.1", 0), runtime, ROOT / "dashboard")
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", runtime, profiler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
        assert not thread.is_alive()


def request(base, body=None, raw=None):
    data = raw if raw is not None else None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + PROFILE_PATH, data=data, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        response = opener.open(req, timeout=15)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        return response.status, json.load(response)


def test_http_observations_and_pruning_plan_are_real_and_usable(live_server):
    base, _, profiler = live_server
    status, payload = request(base)
    assert status == 200 and payload["layers"][0]["observed_tokens"] == 7
    assert payload["layers"][0]["counts"] == [0, 0, 0, 0, 0, 0, 7, 7]
    expected = profiler.snapshot()
    assert payload["layers"][0]["weight_sums"] == list(expected.weight_sums)
    status, plan_data = request(base, {"layer": 3, "action": "plan", "min_tokens": 7, "protected": [1]})
    assert status == 200 and plan_data["applied"] is False
    plan = PruningPlan(tuple(plan_data["kept"]), tuple(plan_data["removed"]))
    assert plan.kept == (1, 6, 7) and plan_data["old_to_new"] == [-1, 0, -1, -1, -1, -1, 1, 2]
    bank = torch.arange(8 * 3 * 5, device="cuda", dtype=torch.float32).reshape(8, 3, 5)
    pruned = prune_expert_tensor(bank, plan)
    x = torch.tensor([[1., 2., -1.]], device="cuda")
    for new_id, old_id in enumerate(plan.kept):
        torch.testing.assert_close(x @ pruned[new_id], x @ bank[old_id], atol=0, rtol=0)
    assert profiler.snapshot() == expected
    print("LIVE_HTTP_MOE_PROFILE_OK observed_tokens=7 actual_gpu_counts=True plan_applied=False "
          "plan_physically_pruned_copy_preserves_experts=True")


def test_reset_affects_real_gpu_counters_and_requires_new_observations(live_server):
    base, _, profiler = live_server
    status, state = request(base, {"layer": 3, "action": "reset"})
    assert status == 200 and state["observed_tokens"] == 0 and state["counts"] == [0] * 8
    assert profiler.snapshot().counts == (0,) * 8
    status, error = request(base, {"layer": 3, "action": "plan"})
    assert status == 400 and "insufficient" in error["error"]["message"]


def test_invalid_or_unbound_requests_do_not_fabricate_success(live_server):
    base, runtime, profiler = live_server
    before = profiler.snapshot()
    for body, expected in (({"layer": 99, "action": "reset"}, 404),
                           ({"layer": 3, "action": "apply"}, 400),
                           ({"layer": 3, "action": "plan", "min_fraction": float("nan")}, 400),
                           ({"layer": 3, "action": "plan", "protected": None}, 400),
                           ({"layer": 3, "action": "reset", "min_tokens": 2}, 400)):
        status, payload = request(base, body)
        assert status == expected and "error" in payload
    assert request(base, raw=b"x" * 4097)[0] == 413
    assert profiler.snapshot() == before
    runtime.silicon_moe_profile = None
    status, error = request(base)
    assert status == 503 and error["error"]["code"] == "moe_profile_unavailable"
