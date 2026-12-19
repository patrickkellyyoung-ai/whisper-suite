"""Live CUDA profiling and physical expert pruning, not invented usage stats."""
import pytest
import torch

from atlas.silicon.kernels.moe_router_cu import topk_softmax
from atlas.silicon.moe_pruner import ExpertActivityProfiler, PruningPlan, prune_expert_tensor


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
def test_native_atomic_counts_and_mass_from_real_router(device):
    logits = torch.arange(37 * 8, device=f"cuda:{device}", dtype=torch.float32).reshape(37, 8)
    weights, ids = topk_softmax(logits, 3)
    profiler = ExpertActivityProfiler(8, device=device)
    profiler.record(ids, weights)
    profiler.record(ids, weights)
    snapshot = profiler.snapshot()
    expected_counts = torch.bincount(ids.cpu().flatten(), minlength=8) * 2
    expected_mass = torch.zeros(8, dtype=torch.float64)
    expected_mass.scatter_add_(0, ids.cpu().flatten(), weights.cpu().double().flatten() * 2)
    assert snapshot.counts == tuple(expected_counts.tolist())
    assert snapshot.observed_tokens == 74
    torch.testing.assert_close(torch.tensor(snapshot.weight_sums, dtype=torch.float64), expected_mass, atol=1e-12, rtol=0)
    plan = profiler.plan(min_tokens=74)
    assert plan.kept == (5, 6, 7) and plan.removed == (0, 1, 2, 3, 4)
    print(f"REAL_GPU_ACTIVITY_OK device={device} tokens={snapshot.observed_tokens} counts={snapshot.counts}")


def test_cross_stream_serialization_snapshot_ownership_and_reset():
    assert torch.cuda.device_count() > 0, "live CUDA required"
    profiler = ExpertActivityProfiler(4)
    with torch.cuda.stream(torch.cuda.Stream()):
        ids = torch.tensor([[0, 1], [1, 2]], device="cuda")
        profiler.record(ids, torch.full((2, 2), .5, device="cuda"))
    frozen = profiler.snapshot()
    with torch.cuda.stream(torch.cuda.Stream()):
        profiler.record(torch.tensor([[2, 2]], device="cuda"), torch.tensor([[.25, .75]], device="cuda"))
    assert frozen.counts == (1, 2, 1, 0)
    assert profiler.snapshot().counts == (1, 2, 3, 0)
    assert profiler.plan(protected=(3,)).kept == (0, 1, 2, 3)
    profiler.reset()
    assert profiler.snapshot().counts == (0, 0, 0, 0)
    assert frozen.counts == (1, 2, 1, 0)
    with pytest.raises(ValueError, match="insufficient"):
        profiler.plan()


def test_pruning_preserves_kept_linear_experts_and_explicit_id_mapping():
    profiler = ExpertActivityProfiler(4)
    profiler.record(torch.tensor([[1, 3], [3, 1]], device="cuda"), torch.ones((2, 2), device="cuda"))
    plan = profiler.plan()
    assert plan.old_to_new == (-1, 0, -1, 1)
    bank = torch.arange(4 * 3 * 5, device="cuda", dtype=torch.float32).reshape(4, 3, 5)
    pruned = prune_expert_tensor(bank, plan)
    assert pruned.shape == (2, 3, 5) and pruned.data_ptr() != bank.data_ptr()
    inputs = torch.tensor([[1., -2., 3.]], device="cuda")
    for new_id, old_id in enumerate(plan.kept):
        torch.testing.assert_close(inputs @ pruned[new_id], inputs @ bank[old_id], atol=0, rtol=0)
    assert pruned.numel() * pruned.element_size() == bank.numel() * bank.element_size() // 2


def test_invalid_observations_and_pruning_never_silently_drop_all_experts():
    profiler = ExpertActivityProfiler(4)
    ids, weights = torch.tensor([[0, 1]], device="cuda"), torch.ones((1, 2), device="cuda")
    with pytest.raises(ValueError, match="outside"):
        profiler.record(torch.tensor([[0, 4]], device="cuda"), weights)
    for invalid in (-1., float("nan"), torch.inf):
        with pytest.raises(ValueError, match="weights"):
            profiler.record(ids, torch.tensor([[invalid, 1.]], device="cuda"))
    assert profiler.snapshot().observed_tokens == 0
    profiler.record(ids, weights)
    with pytest.raises(ValueError, match="retain"):
        profiler.plan(min_count=10)
    assert profiler.plan(min_count=10, protected=(2,)).kept == (2,)
    with pytest.raises(ValueError):
        PruningPlan((0, 0), (1,))
    with pytest.raises(ValueError, match="does not match"):
        prune_expert_tensor(torch.ones((3, 7), device="cuda"), profiler.plan())
