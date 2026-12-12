"""Tests for CudaQuantBuffer and CudaQuantBufferPool (ATLAS-343)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.backends.cuda_quant_buffer import CudaQuantBuffer, CudaQuantBufferPool


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_vram_savings_4x_to_8x_on_rtx3050() -> None:
    torch.cuda.synchronize(0)
    torch.cuda.empty_cache()
    base_alloc = torch.cuda.memory_allocated(0)

    shape = (4096, 4096)  # 32 MiB in FP16
    # 4-bit packed (~4x) and ~2.3-bit IQ2_XS (~7x)
    q4_raw = torch.randint(0, 256, (4096 * 4096 // 2,), dtype=torch.uint8)
    iq2_raw = torch.randint(0, 256, (4096 * 4096 // 4,), dtype=torch.uint8)

    buf_q4 = CudaQuantBuffer.from_packed_bytes(
        "blk.0.attn_q.weight", "Q4_0", shape, q4_raw, device="cuda:0"
    )
    buf_iq2 = CudaQuantBuffer.from_packed_bytes(
        "blk.0.ffn_down.weight", "IQ2_XS", shape, iq2_raw, device="cuda:0"
    )

    assert buf_q4.data.device.type == "cuda"
    assert buf_q4.data.dtype == torch.uint8
    assert 3.9 <= buf_q4.compression_ratio <= 4.1
    assert 7.9 <= buf_iq2.compression_ratio <= 8.1

    pool = CudaQuantBufferPool()
    pool.add(buf_q4)
    pool.add(buf_iq2)

    after_alloc = torch.cuda.memory_allocated(0) - base_alloc
    assert after_alloc <= pool.total_packed_bytes + 4096
    assert 4.0 <= pool.overall_compression_ratio <= 8.0
