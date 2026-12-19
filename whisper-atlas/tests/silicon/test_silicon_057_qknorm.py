"""Numerical LayerNorm and QK RMSNorm validation on actual NVRTC CUDA."""
import pytest
import torch
from torch.nn import functional as F

from atlas.silicon.kernels.qknorm_cu import layer_norm, qk_rms_norm


def _layer_reference(x, weight, bias=None):
    return F.layer_norm(x.cpu().double(), (x.shape[-1],), weight.cpu().double(),
                        None if bias is None else bias.cpu().double(), eps=1e-5).to(x.dtype)


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_layernorm_live_gpus_dtypes_and_affine(device, dtype):
    generator = torch.Generator(device=f"cuda:{device}").manual_seed(57)
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        for columns in (1, 37, 4099):
            x = torch.randn((2, 3, columns), generator=generator, device=f"cuda:{device}").to(dtype)
            weight = torch.randn(columns, generator=generator, device=x.device)
            bias = torch.randn(columns, generator=generator, device=x.device)
            for block in (17, 256):
                for actual_bias in (None, bias):
                    output = layer_norm(x, weight, actual_bias, block_size=block)
                    tol = {torch.float32: 3e-6, torch.float16: 1e-3, torch.bfloat16: 8e-3}[dtype]
                    torch.testing.assert_close(output.cpu(), _layer_reference(x, weight, actual_bias),
                                               atol=tol, rtol=tol)
    torch.cuda.synchronize(device)
    print(f"REAL_GPU_LAYERNORM_OK device={device} dtype={dtype} widths=3 blocks=2")


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
def test_qk_rms_gqa_decode_and_gemma(device):
    query = torch.linspace(-3, 5, 2 * 8 * 1 * 37, device=f"cuda:{device}").reshape(2, 8, 1, 37)
    key = torch.linspace(4, -5, 2 * 2 * 11 * 37, device=query.device).reshape(2, 2, 11, 37)
    qw, kw = torch.linspace(-1, 2, 37, device=query.device), torch.linspace(2, -1, 37, device=query.device)
    for gemma in (False, True):
        actual_q, actual_k = qk_rms_norm(query, key, qw, kw, gemma=gemma, block_size=33)
        for actual, x, weight in ((actual_q, query, qw), (actual_k, key, kw)):
            ref = x.double() * torch.rsqrt(x.double().square().mean(-1, keepdim=True) + 1e-6)
            ref *= weight.double() + int(gemma)
            torch.testing.assert_close(actual.double(), ref, atol=2e-6, rtol=2e-6)


def test_large_offsets_extreme_magnitudes_and_constants():
    assert torch.cuda.device_count() > 0, "live CUDA required"
    x = torch.tensor([[1000000., 1000001., 999999.], [3e38, -3e38, 0.],
                      [3e38, 3e38, 3e38], [0., 0., 0.]], device="cuda")
    weight, bias = torch.ones(3, device="cuda"), torch.tensor([-1., 0., 1.], device="cuda")
    output = layer_norm(x, weight, bias)
    torch.testing.assert_close(output.cpu(), _layer_reference(x, weight, bias), atol=3e-6, rtol=3e-6)
    assert torch.isfinite(output).all()


def test_invalid_and_empty_shapes():
    x, w = torch.ones((2, 3), device="cuda"), torch.ones(3, device="cuda")
    assert layer_norm(x[:0], w).shape == (0, 3)
    for args in ((x.cpu(), w.cpu()), (x, w.cpu()), (x, w[:2]), (x.t(), w),
                 (x.double(), w), (x, w, w.half()), (x.clone().requires_grad_(), w)):
        with pytest.raises(ValueError):
            layer_norm(*args)
    for kwargs in ({"eps": -1.}, {"eps": float("inf")}, {"eps": True}, {"block_size": 0}):
        with pytest.raises(ValueError):
            layer_norm(x, w, **kwargs)
    with pytest.raises(ValueError, match="head dimension"):
        qk_rms_norm(x, torch.ones((2, 4), device="cuda"), w, w)
