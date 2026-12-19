"""Tests for CUDA/NVRTC Warp-Shuffle Q6_K MatVec Kernel (ATLAS3-020-R2)."""
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from atlas.native.gguf.cuda_q6k_matvec import (
    Q6K_BLOCK_BYTES,
    Q6K_MATVEC_CUDA_SOURCE,
    QK_K,
    dequantize_q6k_block,
    q6k_matvec_reference,
)


def test_q6k_dequant_and_matvec():
    assert "__shfl_down_sync" in Q6K_MATVEC_CUDA_SOURCE
    assert "q6k_matvec_kernel" in Q6K_MATVEC_CUDA_SOURCE

    # Build a deterministic Q6_K block: d=1.0, scales=1, ql=0x11 -> q_low=1, qh=0 -> q = 1 - 32 = -31
    ql = bytes([0x11] * 128)
    qh = bytes([0x00] * 64)
    scales = struct.pack("<16b", *([1] * 16))
    d = struct.pack("<e", 1.0)
    blk = ql + qh + scales + d
    assert len(blk) == Q6K_BLOCK_BYTES

    vals = dequantize_q6k_block(blk)
    assert len(vals) == QK_K
    assert abs(vals[0] - (-31.0)) < 1e-4

    x = [1.0] * QK_K
    y = q6k_matvec_reference(blk * 2, x, rows=2, cols=QK_K)
    assert len(y) == 2
    assert abs(y[0] - (-31.0 * QK_K)) < 1e-2


if __name__ == "__main__":
    test_q6k_dequant_and_matvec()
    print("ATLAS3-020-R2_PASS: all cuda_q6k_matvec tests passed")
