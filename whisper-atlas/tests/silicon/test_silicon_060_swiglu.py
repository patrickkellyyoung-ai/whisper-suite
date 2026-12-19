"""Execute fused activations on live GPUs, not a torch fallback."""
import pytest
import torch
from torch.nn import functional as F

from atlas.silicon.kernels.swiglu_cu import geglu, swiglu


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_fused_activations_real_gpu_all_storage_types(device, dtype):
    generator = torch.Generator(device=f"cuda:{device}").manual_seed(60)
    with torch.cuda.device(device), torch.cuda.stream(torch.cuda.Stream(device=device)):
        for shape in ((), (1,), (257,), (3, 5, 1031)):
            gate = (torch.randn(shape, generator=generator, device=f"cuda:{device}") * 4).to(dtype)
            up = torch.randn(shape, generator=generator, device=f"cuda:{device}").to(dtype)
            original = gate.clone()
            for kind in ("silu", "none", "tanh"):
                actual = swiglu(gate, up) if kind == "silu" else geglu(gate, up, approximate=kind)
                activation = F.silu(gate.float()) if kind == "silu" else F.gelu(gate.float(), approximate=kind)
                expected = (activation * up.float()).to(dtype)
                assert actual.dtype == dtype and actual.shape == shape and actual.device == gate.device
                tolerance = {torch.float32: 3e-6, torch.float16: 1e-3, torch.bfloat16: 8e-3}[dtype]
                torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
            torch.testing.assert_close(gate, original, atol=0, rtol=0)
    torch.cuda.synchronize(device)
    print(f"REAL_GPU_GATED_OK device={device} dtype={dtype} shapes=4 activations=3")


def test_half_subnormals_bfloat_nan_and_extreme_silu():
    assert torch.cuda.device_count() > 0, "live CUDA device required"
    # FP16 hardware conversion must not flush input/output subnormals to zero.
    gate = torch.ones(3, dtype=torch.float16, device="cuda")
    up = torch.tensor([2**-24, 2**-20, -2**-20], dtype=torch.float16, device="cuda")
    actual = swiglu(gate, up)
    torch.testing.assert_close(actual, (F.silu(gate.float()) * up.float()).half(), rtol=0, atol=0)
    assert actual[1] != 0
    gate = torch.tensor([-1000., -100., -10., 0., 10., 1000., torch.inf, -torch.inf], device="cuda")
    up = torch.ones_like(gate)
    actual = swiglu(gate, up)
    torch.testing.assert_close(actual[:6], F.silu(gate[:6]), rtol=2e-6, atol=1e-6)
    assert torch.isposinf(actual[6]) and actual[7] == 0
    gate = torch.tensor([float("nan"), 1.], dtype=torch.bfloat16, device="cuda")
    assert torch.isnan(swiglu(gate, torch.ones_like(gate))[0])


def test_empty_and_rejected_inputs():
    values = torch.ones((2, 3), device="cuda")
    assert swiglu(values[:0], values[:0]).shape == (0, 3)
    for left, right in ((values.cpu(), values.cpu()), (values, values.cpu()),
                        (values, values.double()), (values.double(), values.double()),
                        (values, values[:, :1]), (values.t(), values.t())):
        with pytest.raises(ValueError):
            swiglu(left, right)
    with pytest.raises(ValueError, match="inference-only"):
        geglu(values.clone().requires_grad_(), values)
    with pytest.raises(TypeError):
        swiglu([1.], values)
    with pytest.raises(ValueError, match="approximate"):
        geglu(values, values, approximate="fast")
