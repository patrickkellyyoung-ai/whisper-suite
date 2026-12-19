"""SILICON-024: Q5_1 dequantize & fused GEMV kernel acceptance test."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch

from atlas.silicon.kernels.q5_1_cu import (  # noqa: E402
    dequantize_q5_1,
    gemv_q5_1_f32,
    Q5_1_BYTES_PER_BLOCK,
    BLOCK_SIZE,
)


def test_dequantize_q5_1_cpu():
    """Test Q5_1 dequantization on CPU."""
    # Create a test block: d=1.0, m=0.0, qh=0, qs=all zeros
    # fp16 1.0 = 0x3C00, fp16 0.0 = 0x0000
    block = torch.zeros(Q5_1_BYTES_PER_BLOCK, dtype=torch.uint8)
    # d = 1.0 (0x3C00 little-endian: 00 3C)
    block[0] = 0x00
    block[1] = 0x3C
    # m = 0.0 (0x0000)
    block[2] = 0x00
    block[3] = 0x00
    # qh = 0
    block[4:8] = 0
    # qs = 0 (16 bytes of zeros)
    block[8:] = 0

    result = dequantize_q5_1(block.view(1, -1), 1)
    assert result.shape == (32,)
    # All values should be 0 (d*0 + m = 0)
    assert torch.allclose(result, torch.zeros(32))


def test_dequantize_q5_1_with_values():
    """Test Q5_1 dequantization with non-zero values."""
    # d=0.5 (0x3800), m=0.25 (0x3400)
    block = torch.zeros(Q5_1_BYTES_PER_BLOCK, dtype=torch.uint8)
    block[0] = 0x00
    block[1] = 0x38  # d = 0.5
    block[2] = 0x00
    block[3] = 0x34  # m = 0.25
    block[4:8] = 0  # qh = 0
    block[8] = 0x11  # qs: low=1, high=1
    block[9:] = 0

    result = dequantize_q5_1(block.view(1, -1), 1)
    # First element: d*1 + m = 0.5*1 + 0.25 = 0.75
    assert abs(result[0].item() - 0.75) < 1e-6
    # 17th element (index 16): d*1 + m = 0.75
    assert abs(result[16].item() - 0.75) < 1e-6


def test_gemv_q5_1_cpu():
    """Test Q5_1 GEMV on CPU."""
    # Create identity-like weights: 1 block, d=1, m=0, qs = [1, 0, 0, ...]
    block = torch.zeros(Q5_1_BYTES_PER_BLOCK, dtype=torch.uint8)
    block[0] = 0x00
    block[1] = 0x3C  # d = 1.0
    block[2] = 0x00
    block[3] = 0x00  # m = 0.0
    block[4:8] = 0
    block[8] = 0x01  # first element = 1

    x = torch.ones(32, dtype=torch.float32)
    y = gemv_q5_1_f32(block.view(1, -1), x, 1, 32)
    assert y.shape == (1,)
    # y = sum(w * x) = 1*1 + 0*1 + ... = 1
    assert abs(y[0].item() - 1.0) < 1e-6


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
