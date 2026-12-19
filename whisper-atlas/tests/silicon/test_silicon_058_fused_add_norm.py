"""Live hardware tests of one-pass shared-row residual add and RMSNorm."""
import pytest
import torch

from atlas.silicon.kernels.fused_add_norm_cu import fused_add_rms_norm
from atlas.silicon.nvrtc_driver import get_driver
from atlas.silicon.occupancy import _attribute


def _reference(x, residual, weight, gemma):
    summed = (x.cpu().float() + residual.cpu().float()).double()
    normalized = summed * torch.rsqrt(summed.square().mean(-1, keepdim=True) + 1e-6)
    return (normalized * (weight.cpu().double() + int(gemma))).to(x.dtype), summed.to(x.dtype)


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_fused_kernel_two_gpus_three_dtypes(device, dtype):
    generator = torch.Generator(device=f"cuda:{device}").manual_seed(58)
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        for columns in (1, 37, 4099):
            x = torch.randn((2, 3, columns), generator=generator, device=f"cuda:{device}").to(dtype)
            residual = torch.randn(x.shape, generator=generator, device=x.device).to(dtype)
            original = x.clone()
            for weight_dtype in (dtype, torch.float32):
                weight = torch.randn(columns, generator=generator, device=x.device).to(weight_dtype)
                for gemma in (False, True):
                    for block in (17, 256):
                        output, added = fused_add_rms_norm(x, residual, weight, gemma=gemma, block_size=block)
                        expected, expected_added = _reference(x, residual, weight, gemma)
                        tol = {torch.float32: 3e-6, torch.float16: 1e-3, torch.bfloat16: 8e-3}[dtype]
                        torch.testing.assert_close(output.cpu(), expected, rtol=tol, atol=tol)
                        torch.testing.assert_close(added.cpu(), expected_added, rtol=0, atol=0)
            torch.testing.assert_close(x, original, rtol=0, atol=0)
    torch.cuda.synchronize(device)
    print(f"REAL_GPU_ADD_NORM_OK device={device} dtype={dtype} widths=3 gemma_modes=2 blocks=2")


def test_cancellation_extremes_and_shared_memory_limit():
    assert torch.cuda.device_count() > 0, "live CUDA required"
    x = torch.tensor([[1e38, -1e38, 1e38], [1., -2., 3.]], device="cuda")
    residual = torch.tensor([[1e38, 0., -1e38], [-1., 2., -3.]], device="cuda")
    weight = torch.ones(3, device="cuda")
    output, added = fused_add_rms_norm(x, residual, weight)
    expected, expected_added = _reference(x, residual, weight, False)
    torch.testing.assert_close(output.cpu(), expected, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(added.cpu(), expected_added)
    assert torch.count_nonzero(output[1]) == 0
    columns = (_attribute(get_driver().cuda, 0, 8) - 256) // 4
    x = torch.ones((1, columns), device="cuda")
    output, added = fused_add_rms_norm(x, x, torch.ones(columns, device="cuda"))
    torch.testing.assert_close(output, torch.ones_like(output))
    torch.testing.assert_close(added, torch.full_like(added, 2.))
    x = torch.ones((1, columns + 1), device="cuda")
    with pytest.raises(ValueError, match="shared bytes"):
        fused_add_rms_norm(x, x, torch.ones(columns + 1, device="cuda"))


def test_invalid_and_empty_inputs():
    x = torch.ones((2, 3), device="cuda")
    weight = torch.ones(3, device="cuda")
    assert all(value.shape == (0, 3) for value in fused_add_rms_norm(x[:0], x[:0], weight))
    for args in ((x.cpu(), x.cpu(), weight.cpu()), (x, x.double(), weight),
                 (x, x[:, :1], weight), (x, x, weight[:2]),
                 (x.t(), x.t(), weight), (x.clone().requires_grad_(), x, weight)):
        with pytest.raises(ValueError):
            fused_add_rms_norm(*args)
    x = x.detach()
    for kwargs in ({"eps": 0.}, {"eps": float("inf")}, {"gemma": 1}, {"block_size": 0}):
        with pytest.raises(ValueError):
            fused_add_rms_norm(x, x, weight, **kwargs)
