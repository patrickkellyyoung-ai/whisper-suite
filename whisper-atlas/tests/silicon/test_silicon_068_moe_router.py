"""Live NVRTC MoE routing versus stable CPU sort and double precision softmax."""
import pytest
import torch

from atlas.silicon.kernels.moe_router_cu import topk_softmax


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
def test_actual_gpu_routing_expert_counts_k_and_normalization(device):
    generator = torch.Generator(device=f"cuda:{device}").manual_seed(68)
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        for experts in (8, 17, 64, 256):
            logits = torch.randn((2, 3, experts), generator=generator, device=f"cuda:{device}") * 7
            original = logits.clone()
            reference = logits.cpu().double()
            for k in (1, 3, 8, experts):
                expected_ids = reference.argsort(descending=True, stable=True)[..., :k]
                for renormalize in (False, True):
                    weights, ids = topk_softmax(logits, k, renormalize=renormalize)
                    if renormalize:
                        expected_weights = reference.gather(-1, expected_ids).softmax(-1)
                    else:
                        expected_weights = reference.softmax(-1).gather(-1, expected_ids)
                    torch.testing.assert_close(ids.cpu(), expected_ids, atol=0, rtol=0)
                    torch.testing.assert_close(weights.cpu().double(), expected_weights, atol=2e-6, rtol=2e-5)
                    assert ids.dtype == torch.int64 and weights.device == logits.device
            torch.testing.assert_close(logits, original, atol=0, rtol=0)
    torch.cuda.synchronize(device)
    print(f"REAL_GPU_MOE_ROUTER_OK device={device} expert_counts=4 k_values=4 normalization_modes=2")


def test_ties_padded_lanes_and_extreme_logits():
    assert torch.cuda.device_count() > 0, "live CUDA required"
    for constant in (0., -3e38, 3e38):
        logits = torch.full((2, 17), constant, device="cuda")
        for renormalize in (False, True):
            weights, ids = topk_softmax(logits, 8, renormalize=renormalize)
            torch.testing.assert_close(ids.cpu(), torch.arange(8).expand(2, 8), atol=0, rtol=0)
            torch.testing.assert_close(weights.cpu(), torch.full((2, 8), 1 / (8 if renormalize else 17)))
    logits = torch.tensor([3e38, -3e38, 2e38, 1e38, 0., -1e38, -2e38, 3e38], device="cuda")
    weights, ids = topk_softmax(logits, 3)
    torch.testing.assert_close(ids.cpu(), torch.tensor([0, 7, 2]))
    torch.testing.assert_close(weights.cpu(), torch.tensor([.5, .5, 0.]))


def test_finite_validation_empty_and_invalid_inputs():
    x = torch.zeros((2, 8), device="cuda")
    assert all(value.shape == (0, 2) for value in topk_softmax(x[:0], 2))
    for invalid in (float("nan"), torch.inf, -torch.inf):
        bad = x.clone()
        bad[0, 0] = invalid
        with pytest.raises(ValueError, match="finite"):
            topk_softmax(bad, 2)
    for k in (0, 9, True, 1.5):
        with pytest.raises(ValueError, match="k must"):
            topk_softmax(x, k)
    for bad in (x.cpu(), x.double(), x.t(), x[:, :7], x.clone().requires_grad_()):
        with pytest.raises(ValueError):
            topk_softmax(bad, 2)
    with pytest.raises(ValueError, match="renormalize"):
        topk_softmax(x, 2, renormalize=1)
