import copy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.device_count() >= 2),
                                reason="requires dual CUDA (acceptance is cuda:0+cuda:1 / cuda:0+cpu)")

from atlas.backends.torch_cuda_model import TorchCudaModel  # noqa: E402
from atlas.backends.torch_offload import (  # noqa: E402
    SplitExecutor,
    budget_plan,
    layer_byte_sizes,
    layer_split_plan,
    split_model,
)
from atlas.qa.numerical import compare_logits, load_npy  # noqa: E402
from fixture_helpers import GOLDEN_FORMATS, golden_path, load_reference  # noqa: E402
from test_cpu_st_golden import SafetensorsSource  # noqa: E402


def _source():
    return SafetensorsSource(golden_path(GOLDEN_FORMATS["safetensors_single"][0]))


def _fresh_model():
    return TorchCudaModel.from_source(_source(), device="cuda:0")


def _check_matches_golden(executor, ref):
    logits = executor.forward(ref["prompt_ids"])
    golden = load_npy(golden_path("expected_logits_f32.npy"))
    cmp = compare_logits([logits.cpu().tolist()], golden, atol=1e-4, rtol=1e-4)
    print(f" placements={executor.placements()} max_abs={cmp.max_abs:.3e}")
    assert cmp.passed, cmp.reasons
    assert executor.generate_greedy(ref["prompt_ids"], 8) == ref["expected_greedy_next_8"]
    return cmp


def test_cuda0_cuda1_split_matches_golden():
    ref = load_reference()
    plan = layer_split_plan(2, k=1, m=2)  # layer0 cuda:0, layer1 cuda:1
    assert plan.layer_devices == ["cuda:0", "cuda:1"]
    ex = split_model(_fresh_model(), plan)
    p = ex.placements()
    assert p["embed"] == "cuda:0" and p["layer0"] == "cuda:0" and p["layer1"] == "cuda:1"
    _check_matches_golden(ex, ref)


def test_cuda0_cpu_overflow_matches_golden():
    ref = load_reference()
    plan = layer_split_plan(2, k=1, m=1)  # layer0 cuda:0, layer1 cpu overflow
    assert plan.layer_devices == ["cuda:0", "cpu"]
    ex = split_model(_fresh_model(), plan)
    p = ex.placements()
    assert p["layer0"] == "cuda:0" and p["layer1"] == "cpu"
    _check_matches_golden(ex, ref)


def test_all_cpu_plan_matches_golden():
    ref = load_reference()
    plan = layer_split_plan(2, k=0, m=0)
    ex = split_model(_fresh_model(), plan)
    assert ex.placements()["layer0"] == "cpu"
    _check_matches_golden(ex, ref)


def test_memory_budget_planner_overflow_to_cpu():
    model = _fresh_model()
    embed_b, layer_b, head_b = layer_byte_sizes(model)
    # No room on either GPU: everything overflows to CPU.
    plan = budget_plan(layer_b, {"cuda:0": 0, "cuda:1": 0, "cpu": 0},
                       embed_bytes=embed_b, head_bytes=head_b)
    assert plan.layer_devices == ["cpu", "cpu"] and plan.embed_device == "cpu"
    # Room for embed+layer0 on cuda:0 only.
    plan2 = budget_plan(layer_b, {"cuda:0": embed_b + layer_b[0] + 1, "cuda:1": 0, "cpu": 0},
                        embed_bytes=embed_b, head_bytes=head_b)
    assert plan2.embed_device == "cuda:0" and plan2.layer_devices[0] == "cuda:0"
    assert plan2.layer_devices[1] == "cpu"
    # And that budgeted plan actually executes correctly.
    ex = split_model(model, plan2)
    _check_matches_golden(ex, load_reference())


def test_invalid_split_rejected():
    with pytest.raises(ValueError) as exc:
        layer_split_plan(2, k=2, m=1)
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        layer_split_plan(2, k=0, m=3)
    assert isinstance(exc.value, ValueError)
    with pytest.raises(ValueError) as exc:
        budget_plan([100], {"cuda:0": 1000})  # cpu fallback required


    assert isinstance(exc.value, ValueError)
if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-s"])
    if rc == 0:
        print("PASS: cuda:0+cuda:1 and cuda:0+cpu splits match golden logits within 1e-4")
        print("ATLAS-132 PASS: dual-RTX-3050 layer-split & CPU/GPU offloading match golden")
    raise SystemExit(rc)
