"""Live HTTP/CLI controls, NVRTC model arithmetic and actual Q8 CUDA readback."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import threading
import urllib.error
import urllib.request

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.api.app import AtlasRuntimeManager, UnifiedAtlasServer
from atlas.silicon.api_perf_toggles import PERF_PATH, PerformanceController
from atlas.silicon.engine import AtlasPureSiliconEngine


@pytest.fixture(scope="module")
def native_model():
    assert torch.cuda.is_available(), "SILICON-119 requires actual CUDA"
    engine = AtlasPureSiliconEngine(backend="cuda")

    def model(context):
        bias = torch.zeros(8, dtype=torch.float32, device="cuda:0")
        bias[((context[-1] if context else 0) + 1) % 8] = 8.
        logits = engine.elementwise_add(torch.arange(8, device="cuda:0", dtype=torch.float32) / 100., bias)
        assert logits.device.type == "cuda"
        return logits.softmax(0).tolist()

    return model


@pytest.fixture
def live_server(tmp_path, native_model):
    controller = PerformanceController(native_model, draft=native_model, num_kv_heads=1, head_dim=32,
                                       max_kv_tokens=3)
    runtime = AtlasRuntimeManager(tmp_path / "registry.db")
    runtime.silicon_performance = controller
    server = UnifiedAtlasServer(("127.0.0.1", 0), runtime, ROOT / "dashboard")
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", runtime, controller
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
        assert not thread.is_alive()


def request(base, body=None, *, raw=None, path=PERF_PATH):
    data = raw if raw is not None else None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        response = opener.open(req, timeout=30)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        return response.status, json.load(response)


def test_http_speculation_controls_real_nvrtc_model_path(live_server):
    base, _, controller = live_server
    assert request(base)[1]["speculative"] is False
    baseline = controller.generate([0], 12)
    assert baseline.tokens == [1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4]
    assert baseline.stats.draft_evals == 0 and baseline.stats.target_evals == 12
    status, state = request(base, {"speculative": True, "speculation_len": 3})
    assert status == 200 and state["speculation_len"] == 3
    speculative = controller.generate([0], 12)
    assert speculative.tokens == baseline.tokens
    assert speculative.stats.proposed > 0 and speculative.stats.acceptance_rate == 1.
    assert request(base, {"speculative": False})[0] == 200
    assert controller.generate([0], 3).stats.draft_evals == 0
    assert controller.generate([0], 12, eos_token_id=3).tokens == [1, 2, 3]
    print("LIVE_NVRTC_SPECULATION_PASS parity=12_tokens actual_draft_evaluations=True")


def test_q8_toggle_changes_real_storage_and_preserves_context_on_rejection(live_server):
    base, _, controller = live_server
    key = torch.linspace(-2., 2., 32, device="cuda:0").reshape(1, 32)
    value = key.flip(1)
    controller.append_kv(key, value)
    k, v = controller.gather_kv()
    torch.testing.assert_close(k[0], key, rtol=0, atol=0)
    torch.testing.assert_close(v[0], value, rtol=0, atol=0)
    status, state = request(base, {"q8_kv": True, "speculative": True})
    assert status == 409 and state["error"]["code"] == "kv_context_active"
    assert controller.snapshot()["speculative"] is False
    torch.testing.assert_close(controller.gather_kv()[0][0], key, rtol=0, atol=0)
    assert request(base, {"q8_kv": True, "reset_kv": True})[0] == 200
    for i in range(3):
        controller.append_kv(key + i, value - i)
    assert controller._q8.k_blocks[0].shape == (1, 34)
    assert controller._q8.k_blocks[0].dtype == torch.uint8
    k, v = controller.gather_kv()
    assert k.device.type == "cuda" and k.shape == (3, 1, 32)
    for i in range(3):
        torch.testing.assert_close(k[i], key + i, atol=.025, rtol=0)
        torch.testing.assert_close(v[i], value - i, atol=.025, rtol=0)
    with pytest.raises(ValueError, match="capacity"):
        controller.append_kv(key, value)
    assert request(base, {"q8_kv": False})[0] == 409
    assert request(base, {"q8_kv": False, "reset_kv": True})[0] == 200
    controller.append_kv(key, value)
    torch.testing.assert_close(controller.gather_kv()[0][0], key, rtol=0, atol=0)
    print("LIVE_CUDA_Q8_TOGGLE_PASS packed_bytes=34_vs_128 context_reset=explicit")


def test_invalid_http_updates_do_not_mutate_bound_state(live_server):
    base, _, controller = live_server
    previous = controller.snapshot()
    for body in ([], {}, {"speculative": 1}, {"q8_kv": "true"}, {"reset_kv": 1},
                 {"speculation_len": True}, {"speculation_len": 0}, {"speculation_len": 33},
                 {"speculative": True, "unexpected": True}):
        assert request(base, body)[0] == 400
    assert request(base, raw=b"{bad")[0] == 400
    assert request(base, raw=b" " * 4097)[0] == 413
    assert controller.snapshot() == previous
    with pytest.raises(ValueError, match="K/V"):
        controller.append_kv(torch.full((1, 32), float("nan")), torch.ones(1, 32))
    assert controller.snapshot()["kv_tokens"] == 0


def test_missing_draft_and_unbound_runtime_report_errors(live_server, native_model):
    base, runtime, _ = live_server
    runtime.silicon_performance = PerformanceController(native_model, num_kv_heads=1, head_dim=32)
    assert request(base, {"speculative": True})[0] == 400
    runtime.silicon_performance = None
    for body in (None, {"q8_kv": True}):
        status, state = request(base, body)
        assert status == 503 and state["error"]["code"] == "performance_unavailable"
    assert request(base, path="/health")[1]["status"] == "ok"


def test_public_cli_changes_live_server_and_reports_http_failure(live_server):
    base, runtime, controller = live_server
    command = [sys.executable, "-m", "atlas", "silicon", "perf", "--url", base]
    result = subprocess.run(command + ["--speculative", "on", "--q8-kv", "on", "--speculation-len", "2"],
                            cwd=ROOT, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    state = json.loads(result.stdout)
    assert state["speculative"] and state["q8_kv"] and state["speculation_len"] == 2
    assert controller.generate([0], 4).tokens == [1, 2, 3, 4]
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0 and json.loads(result.stdout)["speculative"]
    runtime.silicon_performance = None
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=60)
    assert result.returncode == 1 and "HTTP 503" in result.stderr
    print("PUBLIC_CLI_PERF_PASS real_http_update=True unavailable_exit=1")


def test_cpu_kv_and_probability_validation(native_model):
    controller = PerformanceController(native_model, num_kv_heads=1, head_dim=32, device="cpu")
    controller.update({"q8_kv": True})
    key = torch.arange(32, dtype=torch.float32).reshape(1, 32) / 32
    controller.append_kv(key, -key)
    k, v = controller.gather_kv()
    torch.testing.assert_close(k[0], key, atol=.004, rtol=0)
    torch.testing.assert_close(v[0], -key, atol=.004, rtol=0)
    with pytest.raises(ValueError, match="invalid probability"):
        PerformanceController._model(lambda context: [float("nan"), 1.], ())
    for bad in (True, -1, 4097):
        with pytest.raises(ValueError, match="bounded"):
            controller.generate([0], bad)
    mismatched = PerformanceController(native_model, draft=lambda context: [.5, .5],
                                       num_kv_heads=1, head_dim=32, device="cpu")
    mismatched.update({"speculative": True})
    with pytest.raises(ValueError, match="vocabulary"):
        mismatched.generate([0], 1)


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_119_PERF_TOGGLES_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
