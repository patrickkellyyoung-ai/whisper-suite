"""SILICON-030 NVRTC CUDA IQ4_XS fused dequant-GEMV acceptance suite."""
from __future__ import annotations

import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# Keep NVRTC's optional cache inside the writable workspace in managed runners.
os.environ.setdefault("ATLAS_PTX_CACHE_DIR", str(ROOT / ".atlas_ptx_cache"))

from atlas.silicon.kernels.iq4_xs_cu import (  # noqa: E402
    IQ4_XS_BLOCK_BYTES, IQ4_XS_GEMV_CU, iq4_xs_gemv_cuda,
)
from atlas.backends.cuda_iq4_xs import dequantize_iq4_xs_cpu  # noqa: E402


def make_fixture(rows: int = 4, k: int = 512):
    rng = np.random.default_rng(300_2026)
    blocks = k // 256
    packed = np.zeros((rows, blocks, IQ4_XS_BLOCK_BYTES), dtype=np.uint8)
    for row in range(rows):
        for block in range(blocks):
            raw = packed[row, block]
            struct.pack_into("<e", raw, 0, 0.001 + row * 0.0001 + block * 0.0002)
            struct.pack_into("<H", raw, 2, int(rng.integers(0, 65536)))
            raw[4:8] = rng.integers(0, 256, size=4, dtype=np.uint8)
            raw[8:136] = rng.integers(0, 256, size=128, dtype=np.uint8)
    x = torch.from_numpy(rng.normal(0, 0.02, size=k).astype(np.float32))
    return packed.tobytes(), x, rows, k


def _assert_matches_reference(raw: bytes, x: torch.Tensor, rows: int, k: int,
                              device: str) -> float:
    dequant = dequantize_iq4_xs_cpu(raw, rows, k)
    expected = dequant @ x
    actual = iq4_xs_gemv_cuda(raw, x, rows, k, device=device)
    torch.cuda.synchronize(torch.device(device))
    diff = float((actual.cpu() - expected).abs().max().item())
    assert actual.shape == (rows,) and torch.isfinite(actual).all().item()
    assert torch.allclose(actual.cpu(), expected, atol=1e-3, rtol=1e-4), (
        f"{device} max_diff={diff:.3e}; actual={actual.cpu()} expected={expected}"
    )
    print(f"[IQ4_XS CUDA PASS] {device} fused GEMV max_diff={diff:.2e}")
    return diff


def test_fused_gemv_matches_cpu_reference_on_each_cuda_device():
    assert torch.cuda.is_available(), "SILICON-030 requires a live CUDA GPU"
    raw, x, rows, k = make_fixture()
    assert torch.cuda.device_count() > 0
    for index in range(torch.cuda.device_count()):
        _assert_matches_reference(raw, x, rows, k, f"cuda:{index}")


def test_half_scale_and_nibble_boundaries_match_reference():
    assert torch.cuda.is_available(), "SILICON-030 requires a live CUDA GPU"
    raw = bytearray(IQ4_XS_BLOCK_BYTES)
    struct.pack_into("<e", raw, 0, 0.125)
    struct.pack_into("<H", raw, 2, 0xFFFF)
    raw[4:8] = bytes((0x00, 0xFF, 0x55, 0xAA))
    raw[8:136] = bytes((index * 17) & 0xFF for index in range(128))
    x = torch.ones(256, dtype=torch.float32)
    _assert_matches_reference(bytes(raw), x, 1, 256, "cuda:0")


@pytest.mark.parametrize("raw,x,rows,k,device,error", [
    (bytes(136), torch.ones(256), 0, 256, "cuda:0", ValueError),
    (bytes(136), torch.ones(255), 1, 256, "cuda:0", ValueError),
    (bytes(135), torch.ones(256), 1, 256, "cuda:0", ValueError),
    (bytes(136), torch.ones(256), 1, 255, "cuda:0", ValueError),
    (bytes(136), torch.full((256,), float("nan")), 1, 256, "cuda:0", ValueError),
    (bytes(136), torch.ones(256), 1, 256, "cpu", ValueError),
])
def test_invalid_shape_values_and_non_cuda_targets_fail_clearly(raw, x, rows, k, device, error):
    with pytest.raises(error):
        iq4_xs_gemv_cuda(raw, x, rows, k, device=device)


def test_kernel_fuses_lut_dequantization_into_dot_product():
    assert "iq4_xs_gemv_f32" in IQ4_XS_GEMV_CU
    assert "scale * lut[code]" in IQ4_XS_GEMV_CU
    assert "fmaf(x[index]" in IQ4_XS_GEMV_CU
    assert "dequantized_weights" not in IQ4_XS_GEMV_CU
    assert "llama" not in IQ4_XS_GEMV_CU.lower()


def main() -> int:
    result = int(pytest.main([str(Path(__file__).resolve()), "-q", "-s"]))
    if result == 0:
        print("SILICON-030 PASS: native NVRTC IQ4_XS fused CUDA GEMV")
        print("SILICON030_IQ4_XS_CU_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
