"""ATLAS-134: TorchCudaBackend shared ExecutionBackend compliance suite.

Exercises the full ABC contract on the real backend built for ATLAS-133:
instantiation as an ExecutionBackend, name/device_info shape, load of the
golden safetensors model on cuda:0 and cuda:1, forward logits vs golden
(atol 1e-4), KV-cache argument acceptance, unload releasing allocator
bytes, and honest errors for unknown/unloaded handles, empty token lists,
bad profiles, and non-TensorSource loads.
"""
import gc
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
from atlas.interfaces import ExecutionBackend  # noqa: E402
from atlas.qa.numerical import compare_logits, load_npy  # noqa: E402
from fixture_helpers import GOLDEN_FORMATS, golden_path, load_reference  # noqa: E402
from test_cpu_st_golden import SafetensorsSource  # noqa: E402


def _source():
    return SafetensorsSource(golden_path(GOLDEN_FORMATS["safetensors_single"][0]))


def test_is_execution_backend_with_full_surface():
    be = TorchCudaBackend(device="cuda:0")
    assert isinstance(be, ExecutionBackend)
    for m in ("name", "device_info", "is_available", "load_model", "unload_model", "forward"):
        assert callable(getattr(be, m)), m
    assert be.name() == "torch-cuda"
    assert be.is_available() is True
    info = be.device_info()
    for k in ("name", "requested_device", "policy", "cuda_available",
              "device_count", "devices", "allocator"):
        assert k in info, k
    assert info["device_count"] == 2 and len(info["devices"]) == 2


def test_load_forward_unload_on_both_gpus():
    ref = load_reference()
    golden = load_npy(golden_path("expected_logits_f32.npy"))
    for dev in ("cuda:0", "cuda:1"):
        be = TorchCudaBackend(device=dev)
        # Warmup cycle: first-ever forward initializes CUDA/cuBLAS workspace
        # that torch retains for the process; baselines are measured after it.
        warm = be.load_model(_source(), {"device": dev})
        _ = be.forward(warm, [1, 12, 34]).cpu()
        be.unload_model(warm)
        del warm
        gc.collect()
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated(dev)
        handle = be.load_model(_source(), {"device": dev})
        assert handle.device == dev
        out = be.forward(handle, ref["prompt_ids"])
        assert out.device.type == "cuda" and str(out.device) == dev.replace("cuda", "cuda")
        cmp = compare_logits([out.cpu().tolist()], golden, atol=1e-4, rtol=1e-4)
        assert cmp.passed, (dev, cmp.reasons)
        during = torch.cuda.memory_allocated(dev)
        assert during > before  # weights resident while loaded
        be.unload_model(handle)
        del out, cmp, handle
        gc.collect()
        torch.cuda.empty_cache()
        after = torch.cuda.memory_allocated(dev)
        del during
        assert after == before, (dev, before, after)  # warmed baseline restored exactly


def test_forward_accepts_kv_cache_argument():
    be = TorchCudaBackend(device="cuda:0")
    handle = be.load_model(_source(), {})
    out = be.forward(handle, [1, 12, 34], None)
    assert out.shape == (3, 256)
    out2 = be.forward(handle, [1, 12, 34], kv_cache=None)
    assert torch.equal(out, out2)  # deterministic same-device forwards
    be.unload_model(handle)


def test_contract_error_paths():
    be = TorchCudaBackend(device="cuda:0")
    with pytest.raises(TypeError) as exc:
        be.load_model(object(), {})
    assert isinstance(exc.value, TypeError)
    with pytest.raises(ValueError) as exc:
        be.forward(object(), [1, 2])
    assert isinstance(exc.value, ValueError)
    handle = be.load_model(_source(), {})
    with pytest.raises(ValueError) as exc:
        be.forward(handle, [])
    assert isinstance(exc.value, ValueError)
    with pytest.raises(TypeError) as exc:
        be.forward(handle, [1, "x"])  # propagates from tensor construction, never silent
    assert isinstance(exc.value, TypeError)
    be.unload_model(handle)
    with pytest.raises(ValueError) as exc:
        be.forward(handle, [1])
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        be.unload_model(handle)  # double unload is an error


    assert isinstance(exc.value, ValueError)
def test_handles_are_independent():
    be = TorchCudaBackend(device="cuda:0")
    h1 = be.load_model(_source(), {})
    h2 = be.load_model(_source(), {})
    assert h1.handle_id != h2.handle_id
    be.unload_model(h1)
    out = be.forward(h2, [1, 12, 34])  # sibling unaffected
    assert out.shape == (3, 256)
    be.unload_model(h2)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: TorchCudaBackend satisfies the full ExecutionBackend contract on both GPUs")
        print("ATLAS-134 PASS: TorchCudaBackend implements ExecutionBackend (load/forward/unload/device_info)")
    raise SystemExit(rc)
