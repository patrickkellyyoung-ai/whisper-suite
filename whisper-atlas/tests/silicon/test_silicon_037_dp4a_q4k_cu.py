"""Live CUDA tests for packed Q4_K x Q8_1 dp4a GEMV."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.kernels.dp4a_q4k_cu import (  # noqa: E402
    DP4A_Q4K_CU, gemv_q4k_q8_1_cuda,
)
from atlas.silicon.ref_dequant import dequantize_q4_k  # noqa: E402


def _f16(value: float) -> bytes:
    return struct.pack("<e", value)


def _make_blocks(rows: int, blocks_per_row: int, seed: int = 37):
    gen = torch.Generator().manual_seed(seed)
    q4 = bytearray()
    q8 = bytearray()
    q8_values: list[float] = []
    for _ in range(rows * blocks_per_row):
        block = bytearray(144)
        block[:2] = _f16(0.001)
        block[2:4] = _f16(0.0007)
        block[4:16] = torch.randint(0, 256, (12,), generator=gen, dtype=torch.uint8).numpy().tobytes()
        block[16:144] = torch.randint(0, 256, (128,), generator=gen, dtype=torch.uint8).numpy().tobytes()
        q4.extend(block)
    for _ in range(blocks_per_row * 8):
        qs = torch.randint(-96, 97, (32,), generator=gen, dtype=torch.int8)
        d = 0.01
        scale_sum = float(qs.to(torch.float32).sum()) * d
        block = _f16(d) + qs.view(torch.uint8).numpy().tobytes() + _f16(scale_sum)
        assert len(block) == 36
        q8.extend(block)
        q8_values.extend((qs.to(torch.float32) * d).tolist())
    return (torch.tensor(list(q4), dtype=torch.uint8),
            torch.tensor(list(q8), dtype=torch.uint8), q8_values)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires live CUDA GPU")
@pytest.mark.parametrize("device_index", range(torch.cuda.device_count()))
def test_dp4a_q4k_q8_1_matches_dequantized_oracle(device_index: int):
    rows, blocks_per_row = 3, 2
    q4, q8, act = _make_blocks(rows, blocks_per_row, seed=100 + device_index)
    device = torch.device("cuda", device_index)
    actual = gemv_q4k_q8_1_cuda(q4.to(device), q8.to(device), rows, blocks_per_row * 256)

    x = torch.tensor(act, dtype=torch.float32)
    expected = []
    for row in range(rows):
        first = row * blocks_per_row * 144
        row_bytes = bytes(q4[first:first + blocks_per_row * 144].tolist())
        dequant = torch.tensor(dequantize_q4_k(row_bytes), dtype=torch.float32)
        expected.append(torch.dot(dequant, x))
    expected_tensor = torch.stack(expected).to(device)
    max_diff = float((actual - expected_tensor).abs().max().cpu())
    print(f"[Q4_KxQ8_1 dp4a PASS] cuda:{device_index} max_diff={max_diff:.3e}")
    assert torch.allclose(actual, expected_tensor, atol=0.03, rtol=2e-4), max_diff


def test_rejects_invalid_geometry_and_cpu_tensors():
    q4 = torch.zeros(144, dtype=torch.uint8)
    q8 = torch.zeros(8 * 36, dtype=torch.uint8)
    with pytest.raises(ValueError, match="multiple of 256"):
        gemv_q4k_q8_1_cuda(q4, q8, 1, 128)
    with pytest.raises(ValueError, match="exactly"):
        gemv_q4k_q8_1_cuda(q4[:-1], q8, 1, 256)
    with pytest.raises(ValueError, match="requires CUDA"):
        gemv_q4k_q8_1_cuda(q4, q8, 1, 256)


def test_cuda_source_uses_dp4a_and_fused_packed_inputs():
    assert "__dp4a(" in DP4A_Q4K_CU
    assert "dequantized_weights" not in DP4A_Q4K_CU
    assert "llama" not in DP4A_Q4K_CU.lower()
    assert "scale_min(sub" in DP4A_Q4K_CU


def main() -> None:
    result = pytest.main([__file__, "-q", "-s"])
    if result != pytest.ExitCode.OK:
        raise SystemExit(int(result))
    print("SILICON-037 PASS: Q4_K x Q8_1 __dp4a fused CUDA GEMV")
    print("SILICON037_DP4A_Q4K_Q8_1_OK")


if __name__ == "__main__":
    main()
