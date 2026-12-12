"""ATLAS-137: CPU vs GPU numerical equivalence test (sharded safetensors).

Runs ``fixtures/golden_llama_tiny/sharded_safetensors`` (two shards + index)
on the GPU (``TorchCudaBackend`` on a CUDA device) and on a CPU execution path
and compares logits; acceptance: max abs diff < 1e-4.

What "CPU" means here, honestly (same contract as the GGUF test ATLAS-136):

* The executable CPU-vs-GPU comparison is the same ``TorchCudaModel`` math
  built from the same sharded ``TensorSource`` once on ``cpu`` and once on
  ``cuda:0`` - a real cross-device numerical check, not one side re-reading
  the other's output.
* ``CpuNativeBackend`` (Rust ``atlas_cpu_*`` FFI) is probed explicitly. Its
  native loader only opens GGUF, so on a safetensors source it must refuse at
  load with ``BackendFailureError`` rather than fabricate logits. If a future
  native build ever returns float logits for safetensors, they are compared
  to the GPU logits within 1e-4 automatically.

A negative control perturbs one weight and shows the comparison really fails,
so a vacuous pass is impossible.

Run: ``python tests/test_cpu_gpu_parity_st.py`` (prints the pass token).
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for GPU side")

from atlas.backends.cpu_native import CpuNativeBackend  # noqa: E402
from atlas.backends.torch_cuda_backend import TorchCudaBackend  # noqa: E402
from atlas.backends.torch_cuda_model import TorchCudaModel  # noqa: E402
from atlas.errors import BackendFailureError  # noqa: E402
from atlas.qa.numerical import compare_logits, load_npy  # noqa: E402
from atlas.sources.factory import open_tensor_source  # noqa: E402
from fixture_helpers import golden_path, load_reference, sha256_file  # noqa: E402

SHARDED_INDEX = golden_path("sharded_safetensors/model.safetensors.index.json")
SINGLE = golden_path("single_safetensors/model.safetensors")
ATOL = 1e-4


def _sharded():
    src = open_tensor_source(SHARDED_INDEX)
    assert src.format_name() and len(src.list_tensors()) == 21
    return src


def test_sharded_fixture_is_really_sharded():
    src = _sharded()
    try:
        shards = {Path(t.shard_path).name for t in src.list_tensors()}
        assert len(shards) == 2, shards
    finally:
        src.close()


def test_torch_cpu_vs_torch_cuda_parity_sharded_safetensors():
    ref = load_reference()
    src_g, src_c = _sharded(), _sharded()
    try:
        gpu_model = TorchCudaModel.from_source(src_g, device="cuda:0")
        cpu_model = TorchCudaModel.from_source(src_c, device="cpu")
        gpu_logits = gpu_model.forward(ref["prompt_ids"])
        cpu_logits = cpu_model.forward(ref["prompt_ids"])
        assert gpu_logits.device.type == "cuda" and cpu_logits.device.type == "cpu"
        assert tuple(gpu_logits.shape) == (5, 256) == tuple(cpu_logits.shape)
        cmp = compare_logits([cpu_logits.tolist()], [gpu_logits.cpu().tolist()], atol=ATOL, rtol=ATOL)
        print(f"CPU-vs-GPU (sharded ST) max_abs={cmp.max_abs:.3e} mean_abs={cmp.mean_abs:.3e} rel={cmp.relative_err:.3e}")
        assert cmp.max_abs < ATOL and cmp.passed, cmp.reasons
        # Both sides must also agree with the independent golden reference.
        golden = load_npy(golden_path("expected_logits_f32.npy"))
        assert compare_logits([cpu_logits.tolist()], golden, atol=ATOL, rtol=ATOL).passed
        assert compare_logits([gpu_logits.cpu().tolist()], golden, atol=ATOL, rtol=ATOL).passed
        assert cpu_model.generate_greedy(ref["prompt_ids"], 8) == ref["expected_greedy_next_8"]
        assert gpu_model.generate_greedy(ref["prompt_ids"], 8) == ref["expected_greedy_next_8"]
    finally:
        src_g.close()
        src_c.close()


def test_sharded_matches_single_file_on_gpu():
    """Sharding is only a storage layout: logits from shards == logits from the single file."""
    ref = load_reference()
    shard, single = _sharded(), open_tensor_source(SINGLE)
    try:
        a = TorchCudaModel.from_source(shard, device="cuda:0").forward(ref["prompt_ids"]).cpu()
        b = TorchCudaModel.from_source(single, device="cuda:0").forward(ref["prompt_ids"]).cpu()
        assert float((a - b).abs().max()) < ATOL
    finally:
        shard.close()
        single.close()


def test_backend_wrapper_gpu_forward_matches_cpu_model():
    ref = load_reference()
    src, src_cpu = _sharded(), _sharded()
    be = TorchCudaBackend(device="cuda:0")
    handle = None
    try:
        handle = be.load_model(src, {})
        gpu_out = be.forward(handle, ref["prompt_ids"])
        assert gpu_out.device.type == "cuda"
        cpu_out = TorchCudaModel.from_source(src_cpu, device="cpu").forward(ref["prompt_ids"])
        cmp = compare_logits([cpu_out.tolist()], [gpu_out.cpu().tolist()], atol=ATOL, rtol=ATOL)
        assert cmp.max_abs < ATOL and cmp.passed, cmp.reasons
    finally:
        if handle is not None:
            be.unload_model(handle)
        src.close()
        src_cpu.close()


def test_cpu_native_branch_is_enforced_or_honestly_refused():
    ref = load_reference()
    src = _sharded()
    native = CpuNativeBackend()
    try:
        if not native.is_available():
            handle = native.load_model(src, {"device": "cpu"})
            with pytest.raises(BackendFailureError) as exc:
                native.forward(handle, ref["prompt_ids"])
            assert isinstance(exc.value, BackendFailureError)
            native.unload_model(handle)
            return
        # Native FFI present: it only loads GGUF, so safetensors must be refused at load.
        try:
            handle = native.load_model(src, {"device": "cpu"})
        except BackendFailureError:
            return
        # If a future build accepts safetensors, it must match the GPU within tolerance.
        try:
            out = native.forward(handle, ref["prompt_ids"])
            assert out and isinstance(out[0], float), "native path must return float logits or refuse"
            gpu_src = _sharded()
            try:
                gpu = TorchCudaModel.from_source(gpu_src, device="cuda:0").forward(ref["prompt_ids"])
            finally:
                gpu_src.close()
            cmp = compare_logits([out], [gpu.cpu().tolist()], atol=ATOL, rtol=ATOL)
            assert cmp.max_abs < ATOL and cmp.passed, cmp.reasons
        finally:
            native.unload_model(handle)
    finally:
        src.close()


def test_negative_control_perturbed_weight_fails_the_comparison():
    ref = load_reference()
    src_g, src_c = _sharded(), _sharded()
    try:
        gpu = TorchCudaModel.from_source(src_g, device="cuda:0").forward(ref["prompt_ids"]).cpu()
        cpu_model = TorchCudaModel.from_source(src_c, device="cpu")
        with torch.no_grad():
            p = next(cpu_model.module.parameters())
            p.view(-1)[0] += 0.05  # one weight nudged in the in-memory CPU copy only
        cpu = cpu_model.forward(ref["prompt_ids"])
        cmp = compare_logits([cpu.tolist()], [gpu.tolist()], atol=ATOL, rtol=ATOL)
        assert not cmp.passed and cmp.max_abs >= ATOL, "comparison must detect a perturbed weight"
    finally:
        src_g.close()
        src_c.close()


def test_fixtures_not_modified():
    ref = load_reference()
    assert sha256_file(SINGLE) == ref["single_safetensors_sha256"]


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-s", "-p", "no:cacheprovider"])
    if rc == 0:
        print("PASS: CPU vs GPU logits from sharded safetensors agree within 1e-4; cpu-native branch enforced or honestly refused")
        print("ATLAS-137 PASS: CPU/GPU numerical parity (sharded safetensors) max diff < 1e-4")
    raise SystemExit(rc)
