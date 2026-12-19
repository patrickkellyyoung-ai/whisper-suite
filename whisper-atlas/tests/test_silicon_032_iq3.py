"""SILICON-032: IQ3_XXS / IQ3_S grid dequantize kernel acceptance test."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch

from atlas.silicon.kernels.iq3_cu import (  # noqa: E402
    dequantize_iq3_xxs,
    gemv_iq3_xxs_f32,
    IQ3_XXS_BLOCK_BYTES,
    BLOCK_SIZE,
)


def test_dequantize_iq3_xxs_cpu():
    """Test IQ3_XXS dequantization on CPU."""
    block = torch.zeros(IQ3_XXS_BLOCK_BYTES, dtype=torch.uint8)
    # d = 1.0 (0x3C00)
    block[0] = 0x00
    block[1] = 0x3C
    # qs all zeros
    block[2:66] = 0
    # scales_and_signs: aux32 = 0x00000000 -> db = d * 0.5 = 0.5
    block[66:98] = 0

    result = dequantize_iq3_xxs(block.view(1, -1), 1)
    assert result.shape == (256,)
    # All values should be finite
    assert torch.all(torch.isfinite(result))


def test_dequantize_iq3_xxs_with_values():
    """Test IQ3_XXS dequantization with non-zero values."""
    block = torch.zeros(IQ3_XXS_BLOCK_BYTES, dtype=torch.uint8)
    block[0] = 0x00
    block[1] = 0x3C  # d = 1.0
    # qs: first byte = 0x01 (grid index 1)
    block[2] = 0x01
    block[3:] = 0
    # scales_and_signs: aux32 with scale=0, signs=0
    block[66:98] = 0x00

    result = dequantize_iq3_xxs(block.view(1, -1), 1)
    # First element should be db * grid[1] * sign = 0.5 * (1/3) * 1 = 1/6
    # Grid: {-1, -1/3, 1/3, 1} mapped from 2-bit index
    # Index 1 -> -1/3
    assert abs(result[0].item() - (-1.0/3.0)) < 1e-6


def test_gemv_iq3_xxs_cpu():
    """Test IQ3_XXS GEMV on CPU."""
    block = torch.zeros(IQ3_XXS_BLOCK_BYTES, dtype=torch.uint8)
    block[0] = 0x00
    block[1] = 0x3C  # d = 1.0
    block[2:66] = 0
    block[66:98] = 0

    x = torch.ones(256, dtype=torch.float32)
    y = gemv_iq3_xxs_f32(block.view(1, -1), x, 1, 256)
    assert y.shape == (1,)
    assert torch.isfinite(y[0])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
