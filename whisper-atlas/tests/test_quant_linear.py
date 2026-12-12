"""Tests for ATLAS-353 (atlas/backends/quant_linear.py)."""

import sys
sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")

import torch
from atlas.backends.quant_linear import QUANT_BLOCK_SPECS, QuantLinear


def test_quant_linear_8_types_cpu_and_cuda() -> None:
    assert torch.cuda.is_available(), "CUDA device required for ATLAS-353"
    in_features = 256
    out_features = 4

    x_cpu = torch.randn(2, in_features, dtype=torch.float32)
    x_cuda = x_cpu.to("cuda:0")

    for ggml_type, (block_elems, block_bytes) in QUANT_BLOCK_SPECS.items():
        nb = in_features // block_elems
        packed = torch.randint(0, 255, (out_features * nb * block_bytes,), dtype=torch.uint8)
        # Set valid fp16 scale (0x3400 = 0.25)
        packed_view = packed.view(out_features, nb, block_bytes)
        packed_view[:, :, 0] = 0x00
        packed_view[:, :, 1] = 0x34

        mod_cpu = QuantLinear(in_features, out_features, ggml_type, packed.clone())
        y_cpu = mod_cpu(x_cpu)
        assert y_cpu.shape == (2, out_features)
        assert torch.isfinite(y_cpu).all()

        mod_cuda = QuantLinear(in_features, out_features, ggml_type, packed.to("cuda:0"))
        y_cuda = mod_cuda(x_cuda)
        assert y_cuda.device.type == "cuda"
        assert y_cuda.shape == (2, out_features)
        assert torch.allclose(y_cpu, y_cuda.cpu(), atol=1e-4), f"Mismatch for {ggml_type}"


if __name__ == "__main__":
    test_quant_linear_8_types_cpu_and_cuda()
    print("ATLAS-353 PASS: QuantLinear forward verified on cpu and cuda:0 across all 8 quant types")