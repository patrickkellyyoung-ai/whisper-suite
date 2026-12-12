import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="requires CUDA (ATLAS-130 acceptance is on-CUDA logits)")

from atlas.backends.torch_cuda_model import TorchCudaModel  # noqa: E402
from atlas.qa.numerical import compare_logits, load_npy  # noqa: E402
from fixture_helpers import GOLDEN_FORMATS, golden_path, load_reference  # noqa: E402
from test_cpu_q8_golden import GGUFSource  # noqa: E402
from test_cpu_st_golden import SafetensorsSource  # noqa: E402


def _golden_logits():
    return load_npy(golden_path("expected_logits_f32.npy"))


def test_safetensors_source_matches_golden_logits_on_cuda():
    ref = load_reference()
    source = SafetensorsSource(golden_path(GOLDEN_FORMATS["safetensors_single"][0]))
    model = TorchCudaModel.from_source(source, device="cuda:0")
    logits = model.forward(ref["prompt_ids"])
    assert logits.device.type == "cuda" and logits.shape == (5, 256)
    cmp = compare_logits([logits.cpu().tolist()], _golden_logits(), atol=1e-4, rtol=1e-4)
    print(f"CUDA vs golden: max_abs={cmp.max_abs:.3e} mean_abs={cmp.mean_abs:.3e} rel={cmp.relative_err:.3e}")
    assert cmp.max_abs < 1e-4, cmp.reasons
    assert cmp.passed
    assert model.generate_greedy(ref["prompt_ids"], 8) == ref["expected_greedy_next_8"]


def test_gguf_f32_source_matches_golden_on_cuda():
    ref = load_reference()
    model = TorchCudaModel.from_source(GGUFSource(golden_path("model_f32.gguf")), device="cuda:1")
    logits = model.forward(ref["prompt_ids"])
    cmp = compare_logits([logits.cpu().tolist()], _golden_logits(), atol=1e-4, rtol=1e-4)
    assert cmp.passed, cmp.reasons
    assert model.generate_greedy(ref["prompt_ids"], 8) == ref["expected_greedy_next_8"]


def test_q8_gguf_dequantizes_on_load_and_runs():
    ref = load_reference()
    source = GGUFSource(golden_path("model_q8_0.gguf"))
    assert any(t.dtype == "I8" for t in source.list_tensors())
    model = TorchCudaModel.from_source(source, device="cuda:0")
    logits = model.forward(ref["prompt_ids"])
    assert logits.shape == (5, 256)
    vals = logits.cpu().tolist()
    assert all(isinstance(x, float) and x == x and abs(x) != float("inf")
               for row in vals for x in row)
    # Dequantized Q8 weights are close to F32 weights: top-5 must overlap golden top-5.
    golden_last = _golden_logits()[0][-1]
    golden_top5 = sorted(range(256), key=lambda i: -golden_last[i])[:5]
    q8_top1 = max(range(256), key=lambda i: vals[-1][i])
    assert q8_top1 in golden_top5


def test_missing_tensors_rejected():
    class EmptySource:
        pass
    from atlas.interfaces import TensorSource
    class Src(TensorSource):
        def format_name(self): return "empty"
        def metadata(self): return {}
        def list_tensors(self): return []
        def read_tensor_view(self, name): raise KeyError(name)
        def close(self): pass
    with pytest.raises(ValueError, match="missing required tensors") as exc:
        TorchCudaModel.from_source(Src(), device="cuda:0")


    assert isinstance(exc.value, ValueError)
if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-s"])
    if rc == 0:
        print("PASS: TorchCudaModel from TensorSource (safetensors + GGUF F32) matches golden "
              "logits on CUDA within 1e-4; Q8 dequantizes on load")
        print("ATLAS-130 PASS: TorchCudaModel executes Llama from TensorSource on CUDA within atol 1e-4")
    raise SystemExit(rc)
