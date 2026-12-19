"""Independent CPU-double oracles for live CUDA transformer primitives."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atlas.silicon.kernels.rmsnorm_cu import rms_norm
from atlas.silicon.kernels.qknorm_cu import qk_rms_norm
from atlas.silicon.kernels.rope_cu import apply_rope
from atlas.silicon.kernels.swiglu_cu import swiglu


def random_tensor(shape, device, dtype, seed):
    assert torch.cuda.device_count() >= 2, "requires both live CUDA devices"
    generator = torch.Generator(device=f"cuda:{device}").manual_seed(seed)
    return torch.randn(shape, device=f"cuda:{device}", dtype=dtype, generator=generator)


def rms_reference(values, weight, eps, offset):
    x, w = values.cpu().double(), weight.cpu().double()
    return (x / (x.square().mean(dim=-1, keepdim=True) + eps).sqrt() * (w + offset)).to(values.dtype)


def compare(actual, expected):
    tolerance = {torch.float32: 3e-5, torch.float16: 2e-3, torch.bfloat16: 1e-2}[expected.dtype]
    torch.testing.assert_close(actual.cpu(), expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("device", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("gemma", [False, True])
def test_rmsnorm_learned_weights_odd_width_and_gemma(device, dtype, gemma):
    x = random_tensor((2, 3, 65), device, dtype, 751)
    weight = random_tensor((65,), device, torch.float32, 752)
    before = x.cpu().clone()
    actual = rms_norm(x, weight, eps=1e-5, gemma=gemma, block_size=127)
    compare(actual, rms_reference(x, weight, 1e-5, int(gemma)))
    torch.testing.assert_close(x.cpu(), before, rtol=0, atol=0)


@pytest.mark.parametrize("device", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_qk_norm_independent_head_counts(device, dtype):
    q = random_tensor((2, 8, 3, 33), device, dtype, 753)
    k = random_tensor((2, 2, 9, 33), device, dtype, 754)
    qw = random_tensor((33,), device, torch.float32, 755)
    kw = random_tensor((33,), device, torch.float32, 756)
    actual_q, actual_k = qk_rms_norm(q, k, qw, kw, eps=1e-5, block_size=64)
    compare(actual_q, rms_reference(q, qw, 1e-5, 0))
    compare(actual_k, rms_reference(k, kw, 1e-5, 0))


@pytest.mark.parametrize("device", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("neox", [True, False])
def test_rope_pairs_and_current_stream_on_both_devices(device, dtype, neox):
    x = random_tensor((3, 18), device, dtype, 757)
    before = x.cpu().clone()
    pos, theta, factor = 17, 8192.0, 0.5
    expected = before.double().clone()
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.device(device), torch.cuda.stream(stream):
        stream.wait_stream(torch.cuda.default_stream(device))
        produced = x.clone()
        produced.mul_(0.5)
        actual = apply_rope(produced, pos, theta=theta, freq_scale=factor, neox_style=neox)
    stream.synchronize()
    rounded = (before * 0.5).double()
    for pair in range(9):
        angle = pos * factor * theta ** (-2 * pair / 18)
        i, j = (pair, pair + 9) if neox else (2 * pair, 2 * pair + 1)
        a, b = rounded[:, i], rounded[:, j]
        expected[:, i] = a * math.cos(angle) - b * math.sin(angle)
        expected[:, j] = a * math.sin(angle) + b * math.cos(angle)
    compare(actual, expected.to(dtype))
    torch.testing.assert_close(x.cpu(), before, rtol=0, atol=0)
    assert actual.device.index == device


@pytest.mark.parametrize("device", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_swiglu_negative_saturation_and_odd_tails(device, dtype):
    gate = random_tensor((3, 257), device, dtype, 758) * 12
    up = random_tensor((3, 257), device, dtype, 759)
    g, u = gate.cpu().double(), up.cpu().double()
    expected = (g * g.sigmoid() * u).to(dtype)
    compare(swiglu(gate, up), expected)


def test_rmsnorm_extreme_finite_and_zero_rows():
    x = torch.tensor([[1e30, -1e30, 2e30], [0., 0., 0.]], device="cuda")
    weight = torch.tensor([1., -2., 0.5], device="cuda")
    actual = rms_norm(x, weight)
    assert torch.isfinite(actual).all()
    compare(actual, rms_reference(x, weight, 1e-6, 0))


def main() -> int:
    code = pytest.main([__file__, "-q", "-s"])
    if code == 0:
        print("SILICON-078 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
