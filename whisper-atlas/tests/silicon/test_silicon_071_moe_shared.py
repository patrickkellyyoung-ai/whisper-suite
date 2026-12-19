"""Real GPU shared+routed expert arithmetic, including independent producers."""
import pytest
import torch

from atlas.silicon.moe_shared import accumulate_experts


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_native_parallel_expert_accumulation(device, dtype):
    generator = torch.Generator(device=f"cuda:{device}").manual_seed(71)
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        for shape, experts in (((37,), 1), ((2, 3, 257), 3), ((5, 1031), 8), ((2, 7), 0)):
            shared = torch.randn(shape, generator=generator, device=f"cuda:{device}").to(dtype)
            routed = torch.randn((*shape[:-1], experts, shape[-1]), generator=generator, device=shared.device).to(dtype)
            weights = torch.randn((*shape[:-1], experts), generator=generator, device=shared.device)
            gate = torch.rand(shape[:-1], generator=generator, device=shared.device)
            original = shared.clone()
            for shared_gate in (None, gate):
                result = accumulate_experts(shared, routed, weights, shared_gate=shared_gate)
                expected = shared.cpu().double()
                if shared_gate is not None:
                    expected *= shared_gate.cpu().double().unsqueeze(-1)
                expected += (routed.cpu().double() * weights.cpu().double().unsqueeze(-1)).sum(-2)
                tolerance = {torch.float32: 3e-6, torch.float16: 1e-3, torch.bfloat16: 8e-3}[dtype]
                torch.testing.assert_close(result.cpu(), expected.to(dtype), atol=tolerance, rtol=tolerance)
            torch.testing.assert_close(shared, original, atol=0, rtol=0)
    torch.cuda.synchronize(device)
    print(f"REAL_GPU_EXPERT_MERGE_OK device={device} dtype={dtype} shapes=4 shared_gate_modes=2")


def test_separate_producer_streams_join_before_merge():
    assert torch.cuda.device_count() > 0, "live CUDA required"
    with torch.cuda.device(0):
        a, b = torch.cuda.Stream(), torch.cuda.Stream()
        with torch.cuda.stream(a):
            shared = torch.full((5, 257), 3., device="cuda")
            done_a = a.record_event()
        with torch.cuda.stream(b):
            routed = torch.full((5, 2, 257), 4., device="cuda")
            weights = torch.full((5, 2), .5, device="cuda")
            done_b = b.record_event()
        torch.cuda.current_stream().wait_event(done_a)
        torch.cuda.current_stream().wait_event(done_b)
        result = accumulate_experts(shared, routed, weights)
        torch.testing.assert_close(result, torch.full_like(result, 7.), atol=0, rtol=0)


def test_empty_and_invalid_inputs():
    shared = torch.ones((2, 7), device="cuda")
    routed = torch.ones((2, 3, 7), device="cuda")
    weights = torch.ones((2, 3), device="cuda")
    assert accumulate_experts(shared[:0], routed[:0], weights[:0]).shape == (0, 7)
    for args in ((shared.cpu(), routed.cpu(), weights.cpu()),
                 (shared, routed.half(), weights), (shared, routed, weights.half()),
                 (shared, routed[:, :2], weights), (shared, routed, weights[:, :2]),
                 (shared.clone().requires_grad_(), routed, weights)):
        with pytest.raises(ValueError):
            accumulate_experts(*args)
    with pytest.raises(ValueError, match="shared_gate"):
        accumulate_experts(shared, routed, weights, shared_gate=torch.ones((2, 1), device="cuda"))
