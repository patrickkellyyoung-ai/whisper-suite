"""Tests for the fused residual + RMSNorm CUDA kernel (ATLAS3-042).

GPU tests run the NVRTC-compiled kernel on a real CUDA device and compare with
the float64 oracle. Validation tests run on the host and need no GPU. GPU tests
skip only when torch reports no CUDA device.
"""

import os
import sys

import numpy as np
import pytest

WHISPER_ATLAS = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas"
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, WHISPER_ATLAS):
    if p not in sys.path:
        sys.path.insert(0, p)

import cuda_rmsnorm as rn  # noqa: E402

torch = pytest.importorskip("torch")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


def case(rows, n, seed=0, scale=1.0):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((rows, n)) * scale).astype(np.float32)
    res = (rng.standard_normal((rows, n)) * scale).astype(np.float32)
    w = rng.uniform(0.5, 1.5, n).astype(np.float32)
    return x, res, w


def to_cuda(*arrays):
    return [torch.from_numpy(a).contiguous().cuda() for a in arrays]


def tol(y_ref):
    return 1e-4 * float(np.abs(y_ref).max()) + 1e-5


# ---- oracle ----------------------------------------------------------------

def test_oracle_residual_is_plain_sum():
    x, res, w = case(2, 8)
    _, r = rn.rmsnorm_residual_reference(x, res, w)
    np.testing.assert_allclose(r, x.astype(np.float64) + res, rtol=0, atol=0)


def test_oracle_unit_rms_when_weight_is_one():
    x, res, _ = case(3, 64, seed=2)
    ones = np.ones(64, dtype=np.float32)
    y, _ = rn.rmsnorm_residual_reference(x, res, ones, eps=0.0)
    rms = np.sqrt((y * y).mean(axis=1))
    np.testing.assert_allclose(rms, 1.0, rtol=1e-9)


def test_oracle_zero_input_is_zero():
    z = np.zeros((2, 16), dtype=np.float32)
    y, _ = rn.rmsnorm_residual_reference(z, z, np.ones(16, np.float32))
    assert np.all(y == 0.0)


def test_oracle_eps_stabilises_tiny_inputs():
    x = np.full((1, 4), 1e-9, dtype=np.float32)
    y, _ = rn.rmsnorm_residual_reference(x, np.zeros_like(x), np.ones(4, np.float32), eps=1e-6)
    assert np.all(np.isfinite(y))
    assert np.all(np.abs(y) < 1e-2)


# ---- host validation (no GPU needed) -----------------------------------------

def test_rejects_non_2d_input():
    t = torch.zeros(4)
    with pytest.raises(rn.RMSNormError, match="2-D"):
        rn._validate(t, t, t)


def test_rejects_residual_shape_mismatch():
    x = torch.zeros(2, 8)
    with pytest.raises(rn.RMSNormError, match="residual"):
        rn._validate(x, torch.zeros(2, 4), torch.zeros(8))


def test_rejects_weight_length_mismatch():
    x = torch.zeros(2, 8)
    with pytest.raises(rn.RMSNormError, match="weight"):
        rn._validate(x, x.clone(), torch.zeros(7))


def test_rejects_non_float32():
    x = torch.zeros(2, 8, dtype=torch.float64)
    with pytest.raises(rn.RMSNormError, match="float32"):
        rn._validate(x, x.clone(), torch.zeros(8, dtype=torch.float64))


def test_rejects_cpu_tensor():
    x = torch.zeros(2, 8)
    with pytest.raises(rn.RMSNormError, match="CUDA"):
        rn._validate(x, x.clone(), torch.zeros(8))


@needs_cuda
def test_rejects_non_contiguous_tensor():
    x = torch.zeros(8, 2, device="cuda").t()          # CUDA, but a transposed view
    w = torch.zeros(8, device="cuda")
    with pytest.raises(rn.RMSNormError, match="contiguous"):
        rn._validate(x, x.clone(), w)


# ---- GPU kernel -------------------------------------------------------------

@needs_cuda
def test_kernel_matches_oracle_small_row():
    x, res, w = case(1, 32, seed=1)
    y_ref, r_ref = rn.rmsnorm_residual_reference(x, res, w)
    y, r = rn.rmsnorm_residual_cuda(*to_cuda(x, res, w))
    np.testing.assert_allclose(y.cpu().numpy(), y_ref, atol=tol(y_ref))
    np.testing.assert_allclose(r.cpu().numpy(), r_ref, atol=1e-6)


@needs_cuda
def test_kernel_matches_oracle_row_wider_than_block():
    # 1000 columns > 256 threads: each thread strides several elements.
    x, res, w = case(4, 1000, seed=3)
    y_ref, _ = rn.rmsnorm_residual_reference(x, res, w)
    y, _ = rn.rmsnorm_residual_cuda(*to_cuda(x, res, w))
    np.testing.assert_allclose(y.cpu().numpy(), y_ref, atol=tol(y_ref))


@needs_cuda
def test_kernel_handles_non_multiple_of_block_width():
    x, res, w = case(3, 257, seed=4)   # 257 = 256 + 1 leaves one lone element
    y_ref, _ = rn.rmsnorm_residual_reference(x, res, w)
    y, _ = rn.rmsnorm_residual_cuda(*to_cuda(x, res, w))
    np.testing.assert_allclose(y.cpu().numpy(), y_ref, atol=tol(y_ref))


@needs_cuda
def test_kernel_rows_are_independent():
    x, res, w = case(6, 128, seed=5)
    y_all, _ = rn.rmsnorm_residual_cuda(*to_cuda(x, res, w))
    y_row, _ = rn.rmsnorm_residual_cuda(*to_cuda(x[3:4].copy(), res[3:4].copy(), w))
    np.testing.assert_allclose(y_all.cpu().numpy()[3], y_row.cpu().numpy()[0], atol=1e-6)


@needs_cuda
def test_residual_stream_is_written_exactly():
    x, res, w = case(2, 300, seed=6)
    _, r = rn.rmsnorm_residual_cuda(*to_cuda(x, res, w))
    np.testing.assert_allclose(r.cpu().numpy(), x + res, rtol=0, atol=1e-6)


@needs_cuda
def test_zero_inputs_give_zero_output_on_gpu():
    z = np.zeros((2, 64), dtype=np.float32)
    y, _ = rn.rmsnorm_residual_cuda(*to_cuda(z, z, np.ones(64, np.float32)))
    assert torch.all(y == 0).item()


@needs_cuda
def test_large_magnitudes_stay_finite_and_match():
    x, res, w = case(2, 512, seed=7, scale=1e3)
    y_ref, _ = rn.rmsnorm_residual_reference(x, res, w)
    y, _ = rn.rmsnorm_residual_cuda(*to_cuda(x, res, w))
    out = y.cpu().numpy()
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, y_ref, atol=tol(y_ref))


@needs_cuda
def test_unit_weight_output_has_unit_rms():
    x, res, _ = case(3, 256, seed=8)
    ones = np.ones(256, dtype=np.float32)
    y, _ = rn.rmsnorm_residual_cuda(*to_cuda(x, res, ones), eps=0.0)
    rms = torch.sqrt((y * y).mean(dim=1)).cpu().numpy()
    np.testing.assert_allclose(rms, 1.0, rtol=1e-4)


@needs_cuda
def test_repeated_launches_are_deterministic():
    x, res, w = case(4, 200, seed=9)
    a, _ = rn.rmsnorm_residual_cuda(*to_cuda(x, res, w))
    b, _ = rn.rmsnorm_residual_cuda(*to_cuda(x, res, w))
    assert torch.equal(a, b)


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-042-R2 PASS")
    raise SystemExit(code)
