"""Tests for ATLAS-357 (atlas/backends/cuda_ffn.py)."""

import sys
sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")

import torch
from atlas.backends.cuda_ffn import QuantizedFFN
from atlas.backends.quant_linear import QUANT_BLOCK_SPECS, QuantLinear


def _make_qlinear(in_f: int, out_f: int, ggml_type: str, device: str) -> QuantLinear:
    block_elems, block_bytes = QUANT_BLOCK_SPECS[ggml_type]
    nb = in_f // block_elems
    torch.manual_seed(in_f + out_f)
    packed = torch.randint(0, 255, (out_f * nb * block_bytes,), dtype=torch.uint8)
    pv = packed.view(out_f, nb, block_bytes)
    pv[:, :, 0] = 0x00
    pv[:, :, 1] = 0x34  # 0.25
    return QuantLinear(in_f, out_f, ggml_type, packed.to(device))


def test_cuda_ffn_swiglu_and_geglu_parity() -> None:
    assert torch.cuda.is_available(), "CUDA device required for ATLAS-357"
    d, inter = 256, 256
    x_cpu = torch.randn(2, d, dtype=torch.float32)
    x_cuda = x_cpu.to("cuda:0")

    for act in ("swiglu", "geglu"):
        ffn_cpu = QuantizedFFN(
            _make_qlinear(d, inter, "Q4_K", "cpu"),
            _make_qlinear(d, inter, "Q4_K", "cpu"),
            _make_qlinear(inter, d, "Q5_K", "cpu"),
            activation=act,
        )
        ffn_cuda = QuantizedFFN(
            _make_qlinear(d, inter, "Q4_K", "cuda:0"),
            _make_qlinear(d, inter, "Q4_K", "cuda:0"),
            _make_qlinear(inter, d, "Q5_K", "cuda:0"),
            activation=act,
        )
        y_cpu = ffn_cpu(x_cpu)
        y_cuda = ffn_cuda(x_cuda).cpu()
        max_diff = torch.max(torch.abs(y_cpu - y_cuda)).item()
        assert max_diff < 1e-3, f"{act} CPU/CUDA max_diff={max_diff} exceeded 1e-3"


if __name__ == "__main__":
    test_cuda_ffn_swiglu_and_geglu_parity()
    print("ATLAS-357 PASS: SwiGLU and GeGLU QuantizedFFN verified within 1e-3")