"""Native routing into real pinned-RAM/VRAM expert dispatch with CPU oracle.

Cold experts are transferred from pinned RAM and executed on CUDA by the
existing hybrid dispatcher; this is not a claim of CPU compute for cold paths.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch

from atlas.silicon.kernels.moe_router_cu import topk_softmax
from atlas.silicon.moe_hybrid import HybridMoEDispatcher
from atlas.silicon.nvrtc_driver import get_driver


def _data():
    generator = torch.Generator().manual_seed(81)
    experts = []
    for _ in range(8):
        experts.append(tuple(torch.randn(shape, generator=generator).half() / 4
                             for shape in ((13, 7), (13, 7), (7, 13))))
    inputs = torch.randn((4, 7), generator=generator).half()
    logits = torch.full((4, 8), -5.)
    for row, (first, second) in enumerate(((0, 1), (2, 3), (2, 0), (4, 2))):
        logits[row, first], logits[row, second] = 4., 3.
    return experts, inputs, logits


def _cpu_oracle(inputs, experts, ids, weights):
    """Reproduce documented half storage boundaries using double arithmetic."""
    x = inputs.cpu().half().double()
    result = torch.zeros_like(x).half()
    for token in range(len(x)):
        for slot in range(ids.shape[-1]):
            gate, up, down = experts[int(ids[token, slot])]
            pre = (x[token] @ gate.double().T).half().double()
            activated = (pre / (1 + torch.exp(-pre))).half().double()
            up_value = (x[token] @ up.double().T).half().double()
            product = (activated * up_value).half().double()
            expert_output = (product @ down.double().T).half().double()
            weighted = (expert_output * weights[token, slot].half().double()).half().double()
            result[token] = (result[token].double() + weighted).half()
    return result


def _dispatcher(experts, device, budget, warm):
    dispatcher = HybridMoEDispatcher(vram_budget_experts=budget, device=device)
    for eid, (gate, up, down) in enumerate(experts):
        dispatcher.register_expert(eid, gate, up, down, hot=eid in warm)
    return dispatcher


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
def test_native_router_hybrid_pinned_offload_churn_vs_all_hot_and_cpu(device):
    assert torch.cuda.is_available(), "live CUDA required"
    get_driver()
    experts, inputs, logits = _data()
    with torch.cuda.device(device), torch.inference_mode():
        weights, ids = topk_softmax(logits.to(f"cuda:{device}"), 2)
        expected_ids = logits.argsort(descending=True, stable=True)[:, :2]
        torch.testing.assert_close(ids.cpu(), expected_ids, atol=0, rtol=0)
        expected_weights = logits.double().gather(1, expected_ids).softmax(-1)
        torch.testing.assert_close(weights.cpu().double(), expected_weights, atol=2e-6, rtol=2e-5)
        mixed = _dispatcher(experts, f"cuda:{device}", 2, (0, 1))
        resident = _dispatcher(experts, f"cuda:{device}", 8, tuple(range(8)))
        for cold in mixed._cold_ram.values():
            assert all(t.device.type == "cpu" and t.is_pinned() for t in (cold.w_gate, cold.w_up, cold.w_down))
        assert all(w.w_gate.device == torch.device("cuda", device) for w in mixed._hot_vram.values())
        actual = mixed.dispatch(inputs.to(f"cuda:{device}"), ids, weights)
        hot_result = resident.dispatch(inputs.to(f"cuda:{device}"), ids, weights)
        expected = _cpu_oracle(inputs, experts, ids.cpu(), weights.cpu())
        assert actual.device == torch.device("cuda", device) and actual.dtype == torch.float16
        torch.testing.assert_close(actual, hot_result, atol=0, rtol=0)
        torch.testing.assert_close(actual.cpu(), expected, atol=5e-4, rtol=3e-3)
        assert mixed.stats.vram_hits == 3 and mixed.stats.ram_misses == 5
        assert mixed.stats.promotions == 7 and mixed.stats.evictions == 5
        assert len(mixed._hot_vram) == 2 and resident.stats.ram_misses == 0
        # A cold expert must survive eviction and reproduce its original math.
        repeated = mixed.dispatch(inputs.to(f"cuda:{device}"), ids, weights)
        torch.testing.assert_close(repeated, actual, atol=0, rtol=0)
    print(f"REAL_GPU_HYBRID_MOE_OK device={device} pinned_experts=8 hot_budget=2 "
          "first_dispatch_hits=3 first_dispatch_misses=5 evicted_reload_exact=True")


def test_explicit_cpu_dispatch_and_route_weights_change_real_outputs():
    experts, inputs, logits = _data()
    ids = logits.argsort(descending=True, stable=True)[:, :2]
    weights = logits.gather(1, ids).softmax(-1)
    dispatcher = _dispatcher(experts, "cpu", 2, (0, 1))
    with torch.inference_mode():
        original = dispatcher.dispatch(inputs, ids, weights)
        torch.testing.assert_close(original, _cpu_oracle(inputs, experts, ids, weights), atol=5e-4, rtol=3e-3)
        swapped_weights = weights.flip(-1).contiguous()
        changed = dispatcher.dispatch(inputs, ids, swapped_weights)
        torch.testing.assert_close(changed, _cpu_oracle(inputs, experts, ids, swapped_weights), atol=5e-4, rtol=3e-3)
        assert original.device.type == "cpu" and not torch.allclose(original, changed)
    print("REAL_CPU_MOE_OK expert_matmuls=True changed_router_weights_change_outputs=True")


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("SILICON-081 acceptance requires live CUDA; no skip or mock")
    result = pytest.main([__file__, "-q", "-s"])
    if result == 0:
        print("SILICON_081_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
