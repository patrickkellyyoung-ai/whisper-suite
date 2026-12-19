"""Composed live-GPU routing, profiling, physical pruning and steering proofs.

The small dense expert bank is original test data, not a downloaded model.
These tests establish retained-path arithmetic, not language-model quality.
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
from atlas.silicon.moe_pruner import ExpertActivityProfiler, prune_expert_tensor
from atlas.silicon.moe_shared import accumulate_experts
from atlas.silicon.nvrtc_driver import get_driver
from atlas.silicon.steering import ActivationSteering


class _RoutedBlock(torch.nn.Module):
    def __init__(self, router, experts, shared, profiler=None):
        super().__init__()
        self.register_buffer("router", router)
        self.register_buffer("experts", experts)
        self.register_buffer("shared", shared)
        self.profiler = profiler

    def forward(self, x):
        weights, ids = topk_softmax((x @ self.router).contiguous(), 2)
        if self.profiler is not None:
            self.profiler.record(ids, weights)
        selected = self.experts[ids]
        routed = torch.einsum("th,tkhd->tkd", x, selected).contiguous()
        shared = (x @ self.shared).contiguous()
        return accumulate_experts(shared, routed, weights), ids, weights


def _network(device):
    generator = torch.Generator().manual_seed(83)
    hidden = 9
    router = torch.zeros((hidden, 16))
    router[:, 10] = torch.linspace(.1, .2, hidden)
    router[:, 14] = torch.linspace(.2, .3, hidden)
    experts = torch.randn((16, hidden, hidden), generator=generator) / hidden
    shared = torch.randn((hidden, hidden), generator=generator) / hidden
    inputs = torch.rand((5, hidden), generator=generator) + .1
    readout = torch.randn((hidden, 3), generator=generator) / hidden
    return (_RoutedBlock(router.to(device), experts.to(device), shared.to(device)),
            inputs.to(device), readout.to(device))


def _cpu_reference(block, inputs):
    x = inputs.cpu().double()
    logits = x @ block.router.cpu().double()
    ids = logits.argsort(descending=True, stable=True)[:, :2]
    weights = logits.gather(1, ids).softmax(-1)
    result = x @ block.shared.cpu().double()
    for token in range(len(x)):
        for selected in range(2):
            expert = block.experts[int(ids[token, selected])].cpu().double()
            result[token] += weights[token, selected] * (x[token] @ expert)
    return result, ids, weights


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
def test_observed_dead_expert_pruning_preserves_composed_native_block(device):
    assert torch.cuda.is_available(), "live CUDA hardware required"
    get_driver()
    block, x, _ = _network(f"cuda:{device}")
    profiler = ExpertActivityProfiler(16, device=device)
    block.profiler = profiler
    with torch.inference_mode():
        original, original_ids, original_weights = block(x)
        expected, expected_ids, expected_weights = _cpu_reference(block, x)
        torch.testing.assert_close(original.cpu().double(), expected, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(original_ids.cpu(), expected_ids, atol=0, rtol=0)
        torch.testing.assert_close(original_weights.cpu().double(), expected_weights, atol=2e-6, rtol=2e-5)
        # Preserve six idle experts to keep the router's supported minimum of 8.
        plan = profiler.plan(min_tokens=len(x), protected=(0, 1, 2, 3, 4, 5))
        snapshot = profiler.snapshot()
        assert all(snapshot.counts[expert] == 0 for expert in plan.removed)
        assert len(plan.kept) == len(plan.removed) == 8
        pruned_bank = prune_expert_tensor(block.experts, plan)
        pruned_router = prune_expert_tensor(block.router.T.contiguous(), plan).T.contiguous()
        pruned = _RoutedBlock(pruned_router, pruned_bank, block.shared)
        actual, remapped_ids, weights = pruned(x)
        torch.testing.assert_close(actual, original, atol=2e-6, rtol=2e-5)
        mapping = torch.tensor(plan.old_to_new, device=x.device)
        torch.testing.assert_close(remapped_ids, mapping[original_ids], atol=0, rtol=0)
        torch.testing.assert_close(weights, original_weights, atol=1e-6, rtol=1e-6)
        before = block.experts.numel() + block.router.numel()
        after = pruned.experts.numel() + pruned.router.numel()
        assert after * 2 == before
    print(f"FRONTIER_PRUNING_E2E_OK device={device} observed_tokens={snapshot.observed_tokens} "
          f"bank_and_router_elements={before}->{after} removed={plan.removed}")


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
def test_live_steering_changes_downstream_readout_not_router_or_aux_outputs(device):
    assert torch.cuda.is_available(), "live CUDA hardware required"
    block, x, readout = _network(f"cuda:{device}")
    profiler = ExpertActivityProfiler(16, device=device)
    block.profiler = profiler
    steering = ActivationSteering()
    direction = torch.linspace(-.5, 1., x.shape[-1], device=x.device)
    with torch.inference_mode():
        expected_hidden, expected_ids, expected_weights = _cpu_reference(block, x)
        baseline = (expected_hidden @ readout.cpu().double())
        steering.set_direction(3, direction)
        with steering.attach(block, 3):
            for strength in (.25, -.5, 0.):
                steering.set_strength(3, strength)
                hidden, ids, weights = block(x)
                downstream = hidden @ readout
                oracle = (expected_hidden + strength * direction.cpu().double()) @ readout.cpu().double()
                torch.testing.assert_close(downstream.cpu().double(), oracle, atol=2e-6, rtol=2e-5)
                if strength:
                    assert not torch.allclose(downstream.cpu().double(), baseline)
                torch.testing.assert_close(ids.cpu(), expected_ids, atol=0, rtol=0)
                torch.testing.assert_close(weights.cpu().double(), expected_weights, atol=2e-6, rtol=2e-5)
        restored, _, _ = block(x)
        torch.testing.assert_close(restored.cpu().double(), expected_hidden, atol=2e-6, rtol=2e-5)
        snapshot = profiler.snapshot()
        assert snapshot.observed_tokens == 4 * len(x)
        assert snapshot.counts[10] == snapshot.counts[14] == 4 * len(x)
        assert sum(snapshot.counts) == 8 * len(x)
    print(f"FRONTIER_STEERING_E2E_OK device={device} strengths=3 readout_changed=True router_preserved=True")


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("SILICON-083 acceptance requires live CUDA; no skip or mock")
    result = pytest.main([__file__, "-q", "-s"])
    if result == 0:
        print("SILICON_083_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
