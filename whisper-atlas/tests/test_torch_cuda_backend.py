import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

from atlas.backends.torch_cuda_backend import TorchCudaBackend  # noqa: E402
from atlas.backends.torch_cuda_model import TorchCudaModel  # noqa: E402
from atlas.errors import OutOfMemoryError as AtlasOOMError  # noqa: E402
from atlas.qa.numerical import compare_logits, load_npy  # noqa: E402
from fixture_helpers import GOLDEN_FORMATS, golden_path, load_reference  # noqa: E402
from test_cpu_st_golden import SafetensorsSource  # noqa: E402

OOM = torch.cuda.OutOfMemoryError


def _source():
    return SafetensorsSource(golden_path(GOLDEN_FORMATS["safetensors_single"][0]))


def _raise_once(obj, method="forward"):
    real = getattr(obj, method)
    state = {"calls": 0}
    def flaky(*a, **k):
        state["calls"] += 1
        if state["calls"] == 1:
            raise OOM("simulated CUDA OOM (test injection)")
        return real(*a, **k)
    setattr(obj, method, flaky)
    return state


def test_healthy_forward_reports_gpu_success_honestly():
    be = TorchCudaBackend(device="cuda:0", policy="error")
    assert be.is_available() and be.name() == "torch-cuda"
    assert be.device_info()["device_count"] == 2
    handle = be.load_model(_source(), {})
    out = be.forward(handle, load_reference()["prompt_ids"])
    assert out.device.type == "cuda" and handle.fallback_used is False
    golden = load_npy(golden_path("expected_logits_f32.npy"))
    assert compare_logits([out.cpu().tolist()], golden, atol=1e-4, rtol=1e-4).passed
    be.unload_model(handle)


def test_simulated_forward_oom_error_policy_structured_and_runtime_survives():
    be = TorchCudaBackend(device="cuda:0", policy="error")
    handle = be.load_model(_source(), {})
    _raise_once(handle.model, "forward")
    with pytest.raises(AtlasOOMError) as exc:
        be.forward(handle, [1, 12, 34])
    assert isinstance(exc.value, AtlasOOMError)
    assert handle.cache_clears >= 1 and handle.last_error and "OutOfMemoryError" in handle.last_error
    assert handle.fallback_used is False  # never falsely claimed GPU success via fallback
    # Runtime still alive: next (unpatched-effect) forward succeeds on GPU.
    out = be.forward(handle, [1, 12, 34])
    assert out.device.type == "cuda"
    be.unload_model(handle)


def test_simulated_forward_oom_cpu_policy_falls_back_explicitly():
    be = TorchCudaBackend(device="cuda:0", policy="cpu")
    handle = be.load_model(_source(), {})
    _raise_once(handle.model, "forward")
    out = be.forward(handle, load_reference()["prompt_ids"])
    assert out.device.type == "cpu"
    assert handle.fallback_used is True and handle.cache_clears >= 1
    golden = load_npy(golden_path("expected_logits_f32.npy"))
    assert compare_logits([out.cpu().tolist()], golden, atol=1e-4, rtol=1e-4).passed
    be.unload_model(handle)


def test_simulated_load_oom_both_policies():
    real_factory = TorchCudaModel.from_source
    def flaky_factory(source, device="cuda:0", **kw):
        if str(device).startswith("cuda"):
            raise OOM("simulated load OOM (test injection)")
        return real_factory(source, device=device, **kw)

    be_err = TorchCudaBackend(device="cuda:0", policy="error")
    be_err._factory = flaky_factory
    with pytest.raises(AtlasOOMError) as exc:
        be_err.load_model(_source(), {})

    assert isinstance(exc.value, AtlasOOMError)
    be_cpu = TorchCudaBackend(device="cuda:0", policy="cpu")
    be_cpu._factory = flaky_factory
    handle = be_cpu.load_model(_source(), {})
    assert handle.device == "cpu" and handle.fallback_used is True
    out = be_cpu.forward(handle, [1, 12, 34])
    assert out.device.type == "cpu"
    be_cpu.unload_model(handle)


def test_validation_and_bad_policy():
    with pytest.raises(ValueError) as exc:
        TorchCudaBackend(policy="ignore")
    assert isinstance(exc.value, ValueError)
    be = TorchCudaBackend()
    with pytest.raises(TypeError) as exc:
        be.load_model(object(), {})
    assert isinstance(exc.value, TypeError)
    handle = be.load_model(_source(), {})
    with pytest.raises(ValueError) as exc:
        be.forward(handle, [])
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        be.forward(object(), [1])
    assert isinstance(exc.value, ValueError)
    be.unload_model(handle)
    with pytest.raises(ValueError) as exc:
        be.forward(handle, [1])  # unloaded handle is unknown now


    assert isinstance(exc.value, ValueError)
if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: simulated OOM -> structured error or explicit CPU fallback, cache cleared, runtime survives")
        print("ATLAS-133 PASS: CUDA OOM guard never crashes nor falsely reports GPU success")
    raise SystemExit(rc)
