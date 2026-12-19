"""Actual CUDA steering math and real neural-module hook integration."""
import pytest
import torch

from atlas.silicon.steering import ActivationSteering, steer_activation


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_native_steering_mask_storage_and_sign(device, dtype):
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        x = torch.linspace(-3., 5., 2 * 7 * 257, device=f"cuda:{device}").reshape(2, 7, 257).to(dtype)
        direction = torch.linspace(-1., 1., 257, device=x.device)
        mask = torch.arange(14, device=x.device).reshape(2, 7) % 2 == 0
        original = x.clone()
        for strength in (-2., 0., .75):
            for selected in (None, mask):
                output = steer_activation(x, direction, strength, token_mask=selected)
                delta = direction.double() * strength
                if selected is not None:
                    delta = delta * selected.unsqueeze(-1)
                expected = (x.double() + delta).to(dtype)
                tol = {torch.float32: 1e-6, torch.float16: 1e-3, torch.bfloat16: 8e-3}[dtype]
                torch.testing.assert_close(output, expected, atol=tol, rtol=tol)
        torch.testing.assert_close(x, original, atol=0, rtol=0)
    torch.cuda.synchronize(device)
    print(f"REAL_GPU_STEERING_OK device={device} dtype={dtype} strengths=3 mask_modes=2")


def test_live_hook_affects_downstream_network_and_can_be_removed():
    assert torch.cuda.device_count() > 0, "live CUDA required"
    torch.manual_seed(74)
    block = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Tanh()).cuda()
    downstream = torch.nn.Linear(8, 3).cuda()
    x = torch.arange(16, device="cuda", dtype=torch.float32).reshape(2, 8) / 8
    steering = ActivationSteering()
    direction = torch.linspace(-1., 1., 8, device="cuda")
    with torch.inference_mode():
        baseline_hidden = block(x)
        baseline = downstream(baseline_hidden)
        steering.set_direction(4, direction, strength=.5)
        owned = direction.clone()
        direction.fill_(1000.)
        with steering.attach(block, 4):
            output = downstream(block(x))
            expected = downstream(baseline_hidden + .5 * owned)
            torch.testing.assert_close(output, expected)
            assert not torch.allclose(output, baseline)
            steering.set_strength(4, -1.)
            torch.testing.assert_close(downstream(block(x)), downstream(baseline_hidden - owned))
            steering.clear(4)
            torch.testing.assert_close(downstream(block(x)), baseline)
        torch.testing.assert_close(downstream(block(x)), baseline)


def test_direction_clone_event_cross_stream_and_tuple_aux_preservation():
    class TupleBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.cache = {"position": 3}

        def forward(self, x):
            return x * 2, self.cache

    with torch.cuda.device(0), torch.inference_mode():
        steering = ActivationSteering()
        producer = torch.cuda.Stream()
        with torch.cuda.stream(producer):
            direction = torch.arange(37, device="cuda", dtype=torch.float32)
            steering.set_direction(2, direction, strength=2.)
        block = TupleBlock()
        with steering.attach(block, 2):
            hidden, cache = block(torch.ones((3, 37), device="cuda"))
            expected = 2 + 2 * torch.arange(37, device="cuda", dtype=torch.float32)
            torch.testing.assert_close(hidden, expected.expand_as(hidden))
            assert cache is block.cache


def test_validation_and_empty_batches():
    x, d = torch.ones((2, 7), device="cuda"), torch.ones(7, device="cuda")
    assert steer_activation(x[:0], d, 1.).shape == (0, 7)
    for args in ((x.cpu(), d.cpu(), 1.), (x, d[:3], 1.), (x, d, float("nan")),
                 (x.clone().requires_grad_(), d, 1.)):
        with pytest.raises(ValueError):
            steer_activation(*args)
    with pytest.raises(ValueError, match="token_mask"):
        steer_activation(x, d, 1., token_mask=torch.ones((2, 1), device="cuda", dtype=torch.bool))
    steering = ActivationSteering()
    with pytest.raises(KeyError):
        steering.set_strength(1, .5)
    with pytest.raises(ValueError, match="layer"):
        steering.set_direction(-1, d)
