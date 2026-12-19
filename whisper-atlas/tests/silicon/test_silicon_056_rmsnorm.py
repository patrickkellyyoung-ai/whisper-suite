"""Actual NVRTC RMSNorm execution versus double precision CPU arithmetic."""
import pytest
import torch

from atlas.silicon.kernels.rmsnorm_cu import rms_norm


def _reference(values, weight, eps, gemma):
    x = values.cpu().double()
    gamma = weight.cpu().double() + int(gemma)
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * gamma).to(values.dtype)


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_native_rmsnorm_dtypes_gemma_and_partial_blocks(device, dtype):
    generator = torch.Generator(device=f"cuda:{device}").manual_seed(56)
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        for width in (1, 37, 256, 4099):
            x = torch.randn((2, 3, width), device=f"cuda:{device}", generator=generator).to(dtype)
            for weight_dtype in (torch.float32, torch.float16, torch.bfloat16):
                weight = torch.randn(width, device=x.device, generator=generator).to(weight_dtype)
                for gemma in (False, True):
                    for block in (17, 256):
                        output = rms_norm(x, weight, eps=1e-5, gemma=gemma, block_size=block)
                        tolerance = {torch.float32: 2e-6, torch.float16: 1e-3, torch.bfloat16: 8e-3}[dtype]
                        assert output.dtype == dtype and output.shape == x.shape
                        torch.testing.assert_close(output.cpu(), _reference(x, weight, 1e-5, gemma),
                                                   rtol=tolerance, atol=tolerance)
    torch.cuda.synchronize(device)
    print(f"REAL_GPU_RMSNORM_OK device={device} dtype={dtype} widths=4 weight_dtypes=3 gemma_modes=2 blocks=2")


def test_overflow_resistance_zero_and_subnormal_storage():
    assert torch.cuda.device_count() > 0, "live CUDA required"
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        maximum = 3e38 if dtype != torch.float16 else 60000.
        values = torch.tensor([[maximum, -maximum, maximum / 2], [0., 0., 0.],
                               [2**-24, -2**-24, 0.]], device="cuda", dtype=dtype)
        weight = torch.ones(3, device="cuda")
        output = rms_norm(values, weight)
        tolerance = 8e-3 if dtype == torch.bfloat16 else 1e-3 if dtype == torch.float16 else 2e-6
        torch.testing.assert_close(output.cpu(), _reference(values, weight, 1e-6, False),
                                   atol=tolerance, rtol=tolerance)
        assert torch.isfinite(output).all()
        assert torch.count_nonzero(output[1]) == 0
    # Gemma zero weights represent unit gamma, not a zeroed layer.
    values = torch.ones(37, device="cuda")
    torch.testing.assert_close(rms_norm(values, torch.zeros_like(values), gemma=True), values)


def test_invalid_inputs_empty_batches_and_no_mutation():
    values = torch.ones((2, 3), device="cuda")
    weight = torch.ones(3, device="cuda")
    actual = rms_norm(values, weight)
    assert actual.data_ptr() != values.data_ptr()
    torch.testing.assert_close(values, torch.ones_like(values))
    assert rms_norm(values[:0], weight).shape == (0, 3)
    for kwargs in ({"eps": 0.}, {"eps": float("nan")}, {"eps": 1e-100},
                   {"eps": True}, {"gemma": 1}, {"block_size": 0}):
        with pytest.raises(ValueError):
            rms_norm(values, weight, **kwargs)
    for x, w in ((values.cpu(), weight.cpu()), (values, weight.cpu()),
                 (values.double(), weight), (values, weight[:2]),
                 (values.t(), weight), (values.clone().requires_grad_(), weight)):
        with pytest.raises(ValueError):
            rms_norm(x, w)
