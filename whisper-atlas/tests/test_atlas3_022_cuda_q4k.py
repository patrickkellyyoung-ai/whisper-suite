"""Tests for ATLAS3-022-R2: CUDA/NVRTC tiled Q4_K prefill GEMM, run on the GPU.

The kernel is compiled with NVRTC and launched through the CUDA driver API.
Results are compared against a CPU reference that uses the same Q4_K arithmetic.
"""

import random
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas.native.gguf.cuda_q4k_gemm import (  # noqa: E402
    BLOCK_BYTES,
    ERR_SHAPE,
    QK_K,
    CudaKernelError,
    dequant_block,
    gemm_ref,
    launch_gemm,
)


def random_block(rng):
    d = struct.unpack("<e", struct.pack("<e", rng.uniform(-1, 1)))[0]
    dmin = struct.unpack("<e", struct.pack("<e", rng.uniform(-1, 1)))[0]
    return struct.pack("<ee", d, dmin) + bytes(rng.randrange(256) for _ in range(BLOCK_BYTES - 4))


def random_w(rng, N, K):
    return b"".join(random_block(rng) for _ in range(N * (K // QK_K)))


@pytest.mark.parametrize("M,N,K", [(1, 1, 256), (16, 16, 256), (17, 33, 512), (40, 20, 768)])
def test_gpu_gemm_matches_cpu_reference(M, N, K):
    rng = random.Random(M * 100 + N * 10 + K)
    X = [rng.uniform(-1, 1) for _ in range(M * K)]
    W = random_w(rng, N, K)
    expected = gemm_ref(X, M, K, W, N)
    got = launch_gemm(X, M, K, W, N)
    assert len(got) == M * N
    for g, e in zip(got, expected):
        assert g == pytest.approx(e, rel=1e-3, abs=1e-3)


def test_hand_checked_all_ones_block():
    # d=1, dmin=0, sub-scales 1 and nibbles 1: every weight is 1, so Y = row sums of X.
    scales = bytes([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1])
    block = struct.pack("<ee", 1.0, 0.0) + scales + bytes([0x11] * 128)
    assert dequant_block(block) == [1.0] * QK_K
    X = [float(i % 5) - 2.0 for i in range(2 * QK_K)]
    got = launch_gemm(X, 2, QK_K, block, 1)
    assert got[0] == pytest.approx(sum(X[:QK_K]), abs=1e-3)
    assert got[1] == pytest.approx(sum(X[QK_K:]), abs=1e-3)


def test_minimum_term_is_applied_on_gpu():
    # d=0, dmin=1: the output is -(min of each sub-block) times x. Sub-blocks 0..3 have
    # min 2 and sub-blocks 4..7 have min 0, so only the first half contributes.
    scales = bytes([0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0])
    block = struct.pack("<ee", 0.0, 1.0) + scales + bytes(128)
    X = [0.5] * QK_K
    w = dequant_block(block)
    assert sum(w[:128]) == pytest.approx(-2.0 * 128)   # sanity-check the CPU side first
    assert sum(w[128:]) == pytest.approx(0.0)
    got = launch_gemm(X, 1, QK_K, block, 1)
    assert got[0] == pytest.approx(sum(wi * 0.5 for wi in w), abs=1e-3)


def test_rows_of_w_are_independent_on_gpu():
    rng = random.Random(5)
    K = 256
    W = random_w(rng, 3, K)
    X = [1.0] * K
    full = launch_gemm(X, 1, K, W, 3)
    for n in range(3):
        one = launch_gemm(X, 1, K, W[n * BLOCK_BYTES:(n + 1) * BLOCK_BYTES], 1)
        assert full[n] == pytest.approx(one[0], rel=1e-5, abs=1e-5)


def test_bad_shapes_are_refused_before_launch():
    with pytest.raises(CudaKernelError) as e:
        launch_gemm([0.0] * 255, 1, 255, b"", 1)
    assert e.value.code == ERR_SHAPE
    with pytest.raises(CudaKernelError) as e:
        gemm_ref([0.0] * 10, 1, 256, bytes(BLOCK_BYTES), 1)
    assert e.value.code == ERR_SHAPE


def test_dequant_reference_against_hand_value():
    scales = bytes([3, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    qs = bytes([0x05] + [0] * 127)  # low nibble 5 at group 0, l 0
    block = struct.pack("<ee", 2.0, 0.0) + scales + qs
    out = dequant_block(block)
    assert out[0] == pytest.approx(2.0 * 3 * 5)
