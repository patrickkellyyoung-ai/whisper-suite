"""Tests for the fused QKV single-dispatch CUDA kernel (ATLAS3-137-R2).

GPU tests compile the real CUDA C kernel with NVRTC, execute it on the RTX
3050 over the CUDA driver API, and compare its output against the float64
host oracle. Host validation / launch-plan tests need no GPU.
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

import fused_qkv as fq  # noqa: E402

torch = pytest.importorskip("torch")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


def make_case(T, H, QD, KD, seed=0, scale=0.5):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((T, H)) * scale).astype(np.float32)
    wq = (rng.standard_normal((H, QD)) * scale).astype(np.float32)
    wk = (rng.standard_normal((H, KD)) * scale).astype(np.float32)
    wv = (rng.standard_normal((H, KD)) * scale).astype(np.float32)
    return x, wq, wk, wv


def to_cuda(*arrays):
    return [torch.from_numpy(a).contiguous().cuda() for a in arrays]


def tol(ref, rel=1e-4):
    return rel * float(np.abs(ref).max()) + 1e-5


# ---- host oracle ----------------------------------------------------------

def test_oracle_is_three_plain_matmuls():
    x, wq, wk, wv = make_case(3, 8, 12, 4, seed=1)
    q, k, v = fq.fused_qkv_reference(x, wq, wk, wv)
    np.testing.assert_allclose(q, x.astype(np.float64) @ wq, rtol=0, atol=1e-12)
    np.testing.assert_allclose(k, x.astype(np.float64) @ wk, rtol=0, atol=1e-12)
    np.testing.assert_allclose(v, x.astype(np.float64) @ wv, rtol=0, atol=1e-12)
    assert q.shape == (3, 12) and k.shape == (3, 4) and v.shape == (3, 4)


def test_oracle_zero_input_gives_zero_outputs():
    _, wq, wk, wv = make_case(2, 16, 8, 8, seed=2)
    z = np.zeros((2, 16), dtype=np.float32)
    q, k, v = fq.fused_qkv_reference(z, wq, wk, wv)
    assert np.all(q == 0.0) and np.all(k == 0.0) and np.all(v == 0.0)


# ---- launch plan & host validation (no GPU needed) ---------------------------

def test_plan_launch_single_grid_covers_q_k_v_tiles():
    plan = fq.plan_launch(T=1, H=64, QD=512, KD=128)
    assert plan["launches"] == 1
    assert plan["grid"] == (1, 32 + 2 * 8, 1)      # 32 Q tiles + 8 K + 8 V
    assert plan["block"] == (16, 16, 1)
    assert plan["tiles"] == {"q": 32, "k": 8, "v": 8}


def test_plan_launch_rounds_partial_tiles_up():
    plan = fq.plan_launch(T=17, H=3, QD=20, KD=7)
    assert plan["grid"] == (2, 2 + 2 * 1, 1)


@pytest.mark.parametrize("bad", [
    dict(T=0, H=8, QD=8, KD=8),
    dict(T=2, H=-1, QD=8, KD=8),
    dict(T=2, H=8, QD=0, KD=8),
    dict(T=2, H=8, QD=8, KD=False),
])
def test_plan_launch_rejects_non_positive_dims(bad):
    with pytest.raises(fq.FusedQKVError):
        fq.plan_launch(**bad)


def test_rejects_non_2d_x():
    z = torch.zeros(8, dtype=torch.float32)
    w = torch.zeros(8, 8, dtype=torch.float32)
    with pytest.raises(fq.FusedQKVError, match="2-D"):
        fq._validate_tensors(z, w, w, w)


def test_rejects_weight_hidden_mismatch():
    x = torch.zeros(2, 8, dtype=torch.float32)
    wq = torch.zeros(8, 8, dtype=torch.float32)
    wk = torch.zeros(7, 8, dtype=torch.float32)
    with pytest.raises(fq.FusedQKVError, match="hidden"):
        fq._validate_tensors(x, wq, wk, wq)


def test_rejects_kv_output_dim_mismatch():
    x = torch.zeros(2, 8, dtype=torch.float32)
    wq = torch.zeros(8, 8, dtype=torch.float32)
    wk = torch.zeros(8, 4, dtype=torch.float32)
    wv = torch.zeros(8, 5, dtype=torch.float32)
    with pytest.raises(fq.FusedQKVError, match="same output"):
        fq._validate_tensors(x, wq, wk, wv)


def test_rejects_non_float32():
    x = torch.zeros(2, 8, dtype=torch.float64)
    w = torch.zeros(8, 8, dtype=torch.float64)
    with pytest.raises(fq.FusedQKVError, match="float32"):
        fq._validate_tensors(x, w, w, w)


def test_rejects_cpu_tensor():
    x = torch.zeros(2, 8, dtype=torch.float32)
    w = torch.zeros(8, 8, dtype=torch.float32)
    with pytest.raises(fq.FusedQKVError, match="CUDA"):
        fq._validate_tensors(x, w, w, w)


@needs_cuda
def test_rejects_non_contiguous_cuda_tensor():
    x = torch.zeros(8, 2, device="cuda").t().contiguous().t()  # contiguous!
    x = torch.zeros(8, 2, device="cuda").t()                    # transposed view
    w = torch.zeros(8, 8, device="cuda")
    with pytest.raises(fq.FusedQKVError, match="contiguous"):
        fq._validate_tensors(x, w, w, w)


# ---- real NVRTC + GPU kernel -------------------------------------------------

@needs_cuda
def test_nvrtc_compiles_kernel_to_real_ptx():
    from atlas.silicon.nvrtc_driver import get_driver

    ptx = get_driver().compile_to_ptx(fq.KERNEL_SRC)
    text = ptx.decode("utf-8", "replace")
    assert ".version" in text and ".target" in text
    assert "fused_qkv_kernel" in text
    assert ".visible .entry fused_qkv_kernel" in text


@needs_cuda
def test_gpu_reference_header_projection_exact():
    # One-hot x rows pick single weight rows -> exact expected output values.
    H, QD, KD = 8, 4, 2
    x = np.zeros((U := 2, H), dtype=np.float32)
    x[0, 3] = 1.0
    x[1, 6] = 1.0
    wq = np.arange(H * QD, dtype=np.float32).reshape(H, QD) / 8.0
    wk = (np.arange(H * KD, dtype=np.float32).reshape(H, KD) + 1.0) / 4.0
    wv = -(np.arange(H * KD, dtype=np.float32).reshape(H, KD) + 1.0) / 2.0
    q, k, v = fq.fused_qkv_numpy(x, wq, wk, wv)
    np.testing.assert_allclose(q[0], wq[3], rtol=0, atol=1e-6)
    np.testing.assert_allclose(q[1], wq[6], rtol=0, atol=1e-6)
    np.testing.assert_allclose(k[0], wk[3], rtol=0, atol=1e-6)
    np.testing.assert_allclose(k[1], wk[6], rtol=0, atol=1e-6)
    np.testing.assert_allclose(v[0], wv[3], rtol=0, atol=1e-6)
    np.testing.assert_allclose(v[1], wv[6], rtol=0, atol=1e-6)
    assert U == 2


@needs_cuda
def test_kernel_matches_oracle_mha():
    x, wq, wk, wv = make_case(4, 64, 64, 64, seed=10)
    q_ref, k_ref, v_ref = fq.fused_qkv_reference(x, wq, wk, wv)
    q, k, v = fq.fused_qkv_cuda(*to_cuda(x, wq, wk, wv))
    for got, ref in ((q, q_ref), (k, k_ref), (v, v_ref)):
        np.testing.assert_allclose(got.cpu().numpy(), ref, atol=tol(ref))


@needs_cuda
def test_kernel_matches_oracle_gqa(q_dims=(128, 32)):
    QD, KD = q_dims
    x, wq, wk, wv = make_case(3, 96, QD, KD, seed=11)
    q_ref, k_ref, v_ref = fq.fused_qkv_reference(x, wq, wk, wv)
    q, k, v = fq.fused_qkv_cuda(*to_cuda(x, wq, wk, wv))
    assert q.shape == (3, QD) and k.shape == (3, KD) and v.shape == (3, KD)
    for got, ref in ((q, q_ref), (k, k_ref), (v, v_ref)):
        np.testing.assert_allclose(got.cpu().numpy(), ref, atol=tol(ref))


@needs_cuda
def test_kernel_single_token_decode():
    x, wq, wk, wv = make_case(1, 128, 256, 64, seed=12)
    q_ref, k_ref, v_ref = fq.fused_qkv_reference(x, wq, wk, wv)
    q, k, v = fq.fused_qkv_cuda(*to_cuda(x, wq, wk, wv))
    for got, ref in ((q, q_ref), (k, k_ref), (v, v_ref)):
        np.testing.assert_allclose(got.cpu().numpy(), ref, atol=tol(ref))


@needs_cuda
def test_kernel_partial_tiles_non_multiple_of_16():
    # H=37, T=5, QD=20, KD=7 exercise every masked edge in the tiled kernel.
    x, wq, wk, wv = make_case(5, 37, 20, 7, seed=13)
    q_ref, k_ref, v_ref = fq.fused_qkv_reference(x, wq, wk, wv)
    q, k, v = fq.fused_qkv_cuda(*to_cuda(x, wq, wk, wv))
    for got, ref in ((q, q_ref), (k, k_ref), (v, v_ref)):
        np.testing.assert_allclose(got.cpu().numpy(), ref, atol=tol(ref))


@needs_cuda
def test_kernel_larger_multi_tile_problem():
    x, wq, wk, wv = make_case(17, 256, 512, 128, seed=14)
    q_ref, k_ref, v_ref = fq.fused_qkv_reference(x, wq, wk, wv)
    q, k, v = fq.fused_qkv_cuda(*to_cuda(x, wq, wk, wv))
    for got, ref in ((q, q_ref), (k, k_ref), (v, v_ref)):
        np.testing.assert_allclose(got.cpu().numpy(), ref, atol=tol(ref))


@needs_cuda
def test_kernel_is_deterministic():
    x, wq, wk, wv = make_case(6, 80, 48, 24, seed=15)
    a = fq.fused_qkv_cuda(*to_cuda(x, wq, wk, wv))
    b = fq.fused_qkv_cuda(*to_cuda(x, wq, wk, wv))
    for ta, tb in zip(a, b):
        assert torch.equal(ta, tb)


@needs_cuda
def test_kernel_zero_x_gives_zero_outputs():
    _, wq, wk, wv = make_case(3, 32, 16, 8, seed=16)
    z = np.zeros((3, 32), dtype=np.float32)
    q, k, v = fq.fused_qkv_cuda(*to_cuda(z, wq, wk, wv))
    assert torch.all(q == 0).item()
    assert torch.all(k == 0).item()
    assert torch.all(v == 0).item()


@needs_cuda
def test_single_dispatch_one_launch_only(monkeypatch):
    """The fused path must issue exactly ONE cuLaunchKernel for Q, K and V."""
    from atlas.silicon.nvrtc_driver import get_driver

    x, wq, wk, wv = make_case(9, 64, 96, 32, seed=17)
    tensors = to_cuda(x, wq, wk, wv)
    driver = get_driver()
    calls = []
    real_launch = driver.launch

    def counting_launch(func, grid, block, args, **kw):
        calls.append((grid, block, len(args)))
        return real_launch(func, grid, block, args, **kw)

    # Warm the module once so get_function's setup isn't mixed in.
    fq.fused_qkv_cuda(*tensors)
    calls.clear()
    monkeypatch.setattr(driver, "launch", counting_launch)
    q, k, v = fq.fused_qkv_cuda(*tensors)
    assert len(calls) == 1
    grid, block, nargs = calls[0]
    plan = fq.plan_launch(9, 64, 96, 32)
    assert grid == plan["grid"] and block == plan["block"]
    assert nargs == 11
    # Single launch really produced all three outputs with real numbers.
    q_ref, k_ref, v_ref = fq.fused_qkv_reference(x, wq, wk, wv)
    np.testing.assert_allclose(q.cpu().numpy(), q_ref, atol=tol(q_ref))
    np.testing.assert_allclose(k.cpu().numpy(), k_ref, atol=tol(k_ref))
    np.testing.assert_allclose(v.cpu().numpy(), v_ref, atol=tol(v_ref))


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3_137_OK")
    raise SystemExit(code)
