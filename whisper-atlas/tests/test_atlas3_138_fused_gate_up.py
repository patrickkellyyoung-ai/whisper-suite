"""Tests for ATLAS3-138-R2: fused gate+up SwiGLU projection CUDA kernel.

The numerical tests compile the CUDA C source with NVRTC and execute it on the
real GPU through the driver API. Set ``ATLAS_REQUIRE_GPU=1`` (done by the
module's ``main()``) to turn a missing GPU into a failure instead of a skip.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.native.perf import fused_gate_up as fg  # noqa: E402


# ---- fixtures -----------------------------------------------------------------

@pytest.fixture(scope="module")
def driver():
    try:
        return fg.CudaDriver()
    except (fg.CudaUnavailableError, fg.CudaDriverError) as exc:
        if os.environ.get("ATLAS_REQUIRE_GPU"):
            pytest.fail(f"GPU required but unavailable: {exc}")
        pytest.skip(f"CUDA unavailable: {exc}")


@pytest.fixture(scope="module")
def kernel(driver):
    return fg.FusedGateUpKernel(driver=driver)


def _rand(rng, m, k, n, scale=0.25):
    x = rng.standard_normal((m, k)).astype(np.float32)
    wg = (rng.standard_normal((n, k)) * scale).astype(np.float32)
    wu = (rng.standard_normal((n, k)) * scale).astype(np.float32)
    return x, wg, wu


# ---- source & static contract -------------------------------------------------

def test_source_declares_single_fused_kernel():
    src = fg.cuda_source()
    assert 'extern "C" __global__ void fused_gate_up_kernel' in src
    assert "silu_f" in src and "gelu_tanh_f" in src
    assert src.count("__global__") == 1
    assert "#include" not in src  # NVRTC built-ins only


def test_source_tiles_through_shared_memory():
    src = fg.cuda_source()
    assert "__shared__ float xs[BM][BK]" in src
    assert "__shared__ float wgs[BN][BK]" in src
    assert "__shared__ float wus[BN][BK]" in src
    assert src.count("__syncthreads()") == 2
    assert "out[row * n + col] = act * acc_u;" in src


def test_tile_constants_cover_thread_block():
    assert fg.THREADS_X == fg.BM and fg.THREADS_Y == fg.BN
    assert fg.THREADS == fg.THREADS_X * fg.THREADS_Y == 256
    assert fg.KERNEL_NAME == "fused_gate_up_kernel"


def test_launch_grid_rounds_up_to_tiles():
    assert fg.launch_grid(1, 1) == (1, 1)
    assert fg.launch_grid(32, 8) == (1, 1)
    assert fg.launch_grid(33, 9) == (2, 2)
    assert fg.launch_grid(65, 40) == (5, 3)
    assert fg.launch_grid(1000, 777) == ((777 + 7) // 8, (1000 + 31) // 32)


def test_launch_grid_rejects_bad_args():
    for bad in (-1, 1.5, True, "4"):
        with pytest.raises(fg.FusedGateUpError):
            fg.launch_grid(bad, 4)
        with pytest.raises(fg.FusedGateUpError):
            fg.launch_grid(4, bad)


# ---- validation & helpers -----------------------------------------------------

def test_pack_weights_stacks_gate_then_up():
    rng = np.random.default_rng(1)
    wg = rng.standard_normal((3, 5)).astype(np.float32)
    wu = rng.standard_normal((3, 5)).astype(np.float32)
    packed = fg.pack_weights(wg, wu)
    assert packed.shape == (6, 5)
    assert packed.dtype == np.float32
    assert np.array_equal(packed[:3], wg)
    assert np.array_equal(packed[3:], wu)


def test_pack_weights_rejects_mismatch():
    wg = np.zeros((3, 5), dtype=np.float32)
    with pytest.raises(fg.FusedGateUpError):
        fg.pack_weights(wg, np.zeros((2, 5), dtype=np.float32))


def test_validate_returns_dims():
    rng = np.random.default_rng(2)
    x, wg, wu = _rand(rng, 7, 9, 5)
    assert fg.validate(x, wg, wu, "swiglu") == (7, 9, 5)


def test_validate_rejects_bad_inputs():
    rng = np.random.default_rng(3)
    x, wg, wu = _rand(rng, 4, 6, 5)
    with pytest.raises(fg.FusedGateUpError):
        fg.validate(x, wg, wu, "relu")
    with pytest.raises(fg.FusedGateUpError):
        fg.validate(x.astype(np.float64), wg, wu, "swiglu")
    with pytest.raises(fg.FusedGateUpError):
        fg.validate(list(x), wg, wu, "swiglu")
    with pytest.raises(fg.FusedGateUpError):
        fg.validate(x.reshape(-1), wg, wu, "swiglu")
    with pytest.raises(fg.FusedGateUpError):
        fg.validate(np.zeros((0, 6), dtype=np.float32), wg, wu, "swiglu")
    bad = x.copy()
    bad[0, 0] = np.nan
    with pytest.raises(fg.FusedGateUpError):
        fg.validate(bad, wg, wu, "swiglu")
    bad = wg.copy()
    bad[0, 0] = np.inf
    with pytest.raises(fg.FusedGateUpError):
        fg.validate(x, bad, wu, "swiglu")
    with pytest.raises(fg.FusedGateUpError):
        fg.validate(x[:, :5], wg, wu, "swiglu")
    with pytest.raises(fg.FusedGateUpError):
        fg.validate(x, wg, wu[:4], "swiglu")


def test_reference_matches_explicit_silu_formula():
    rng = np.random.default_rng(4)
    x, wg, wu = _rand(rng, 3, 4, 2)
    gate = x.astype(np.float64) @ wg.astype(np.float64).T
    up = x.astype(np.float64) @ wu.astype(np.float64).T
    expected = (gate / (1.0 + np.exp(-gate))) * up
    np.testing.assert_allclose(fg.reference(x, wg, wu, "swiglu"), expected, rtol=1e-12, atol=1e-12)


def test_cost_model_reports_single_launch():
    cost = fg.producer_consumer_cost(64, 128, 256)
    assert cost["launches"] == 1
    assert cost["unfused_launches"] == 3
    assert cost["launch_reduction"] == 3
    assert cost["tiles"] == (128 // 8) * (64 // 32)
    assert cost["ktiles"] == 8
    assert cost["global_memory_saved"] > 0


# ---- offline fake driver path -------------------------------------------------

class _FakeDriver:
    """Records calls and returns a fixed output buffer."""

    def __init__(self, out: np.ndarray):
        self.out = out
        self.launches = []
        self.copies = []
        self.freed = []
        self._next = 0

    def load_module(self, ptx):
        self.ptx = ptx
        return "module"

    def function(self, module, name):
        self.fn_name = name
        return "function"

    def alloc(self, nbytes):
        self._next += 1
        return self._next

    def copy_h2d(self, ptr, data):
        self.copies.append((ptr, bytes(data)))

    def launch(self, fn, grid, block, x_ptr, w_ptr, out_ptr, m, n, k, mode):
        self.launches.append((fn, grid, block, m, n, k, mode, out_ptr))

    def copy_d2h(self, ptr, nbytes):
        return self.out.astype(np.float32).tobytes()[:nbytes]

    def free(self, ptr):
        self.freed.append(ptr)


def test_fake_driver_gets_exactly_one_launch_per_call():
    rng = np.random.default_rng(5)
    x, wg, wu = _rand(rng, 5, 7, 3)
    fake = _FakeDriver(np.zeros((5, 3), dtype=np.float32))
    kernel = fg.FusedGateUpKernel(compiler=lambda src, arch: b"PTX", driver=fake)
    out = kernel(x, wg, wu, "geglu")
    assert out.shape == (5, 3)
    assert fake.fn_name == fg.KERNEL_NAME
    assert len(fake.launches) == 1
    fn, grid, block, m, n, k, mode, _ = fake.launches[0]
    assert (grid, block) == ((1, 1), (32, 8))
    assert (m, n, k, mode) == (5, 3, 7, fg.ACTIVATIONS["geglu"])
    assert sorted(fake.freed) == [1, 2, 3]
    # Allocated gate+up weight buffer has 2*N*K floats.
    w_ptr, w_bytes = fake.copies[1]
    assert len(w_bytes) == 2 * 3 * 7 * 4


def test_fake_driver_frees_buffers_when_launch_fails():
    rng = np.random.default_rng(6)
    x, wg, wu = _rand(rng, 4, 4, 4)
    fake = _FakeDriver(np.zeros((4, 4), dtype=np.float32))

    def boom(*args, **kwargs):
        raise fg.CudaDriverError("launch failed")

    fake.launch = boom
    kernel = fg.FusedGateUpKernel(compiler=lambda src, arch: b"PTX", driver=fake)
    with pytest.raises(fg.CudaDriverError):
        kernel(x, wg, wu)
    assert sorted(fake.freed) == [1, 2, 3]


def test_empty_ptx_is_rejected():
    with pytest.raises(fg.CudaUnavailableError):
        fg.FusedGateUpKernel(compiler=lambda src, arch: b"", driver=_FakeDriver(np.zeros((1, 1), np.float32)))


def test_launch_gate_up_uses_injected_kernel():
    rng = np.random.default_rng(7)
    x, wg, wu = _rand(rng, 3, 5, 2)
    calls = []

    def fake_kernel(a, b, c, mode):
        calls.append((a.shape, b.shape, c.shape, mode))
        return np.ones((a.shape[0], b.shape[0]), dtype=np.float32)

    out = fg.launch_gate_up(x, wg, wu, "swiglu", kernel=fake_kernel)
    assert out.shape == (3, 2)
    assert calls == [((3, 5), (2, 5), (2, 5), "swiglu")]
    with pytest.raises(fg.FusedGateUpError):
        fg.launch_gate_up(x, wg, wu, "bogus", kernel=fake_kernel)


# ---- real GPU execution -------------------------------------------------------

def test_ptx_compiles_and_contains_kernel():
    ptx = fg.compile_ptx(fg.cuda_source())
    assert ptx.startswith(b"//")
    assert b".visible .entry fused_gate_up_kernel" in ptx
    assert b".target sm_" in ptx


@pytest.mark.parametrize("m,n,k", [
    (1, 1, 1),
    (1, 1, 33),
    (4, 4, 4),
    (7, 13, 9),
    (31, 7, 31),
    (32, 8, 32),
    (33, 9, 33),
    (65, 40, 70),
    (17, 129, 64),
])
def test_gpu_matches_reference_swiglu(kernel, m, n, k):
    rng = np.random.default_rng(100 + m * 31 + n * 7 + k)
    x, wg, wu = _rand(rng, m, k, n)
    out = kernel(x, wg, wu, "swiglu")
    ref = fg.reference(x, wg, wu, "swiglu")
    assert out.shape == (m, n) and out.dtype == np.float32
    np.testing.assert_allclose(out, ref, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("m,n,k", [(5, 11, 12), (32, 8, 32), (40, 24, 65)])
def test_gpu_matches_reference_geglu(kernel, m, n, k):
    rng = np.random.default_rng(500 + m + n + k)
    x, wg, wu = _rand(rng, m, k, n, scale=0.2)
    out = kernel(x, wg, wu, "geglu")
    ref = fg.reference(x, wg, wu, "geglu")
    np.testing.assert_allclose(out, ref, rtol=2e-4, atol=2e-4)


def test_gpu_exact_hand_computed_case(kernel):
    # K=1 makes each output element trivial to compute by hand.
    x = np.array([[2.0], [-1.0]], dtype=np.float32)
    wg = np.array([[0.0], [1.0], [-2.0]], dtype=np.float32)
    wu = np.array([[1.0], [3.0], [0.5]], dtype=np.float32)
    out = kernel(x, wg, wu, "swiglu")
    gate = x.astype(np.float64) @ wg.astype(np.float64).T
    up = x.astype(np.float64) @ wu.astype(np.float64).T
    expected = (gate / (1.0 + np.exp(-gate))) * up
    np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-6)
    # x=2, gate=0 => out must be exactly zero.
    assert out[0, 0] == 0.0


def test_gpu_zero_up_weights_zero_output(kernel):
    rng = np.random.default_rng(8)
    x, wg, wu = _rand(rng, 9, 17, 6)
    out = kernel(x, wg, np.zeros_like(wu), "swiglu")
    assert np.all(out == 0.0)


def test_gpu_saturation_extremes_are_finite(kernel):
    m, n, k = 4, 4, 4
    x = np.full((m, k), 50.0, dtype=np.float32)
    wg = np.full((n, k), 0.5, dtype=np.float32)    # gate = +100
    wu = np.full((n, k), 0.25, dtype=np.float32)   # up = +50
    out = kernel(x, wg, wu, "swiglu")
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, 100.0 * 50.0, rtol=1e-5)
    out_neg = kernel(-x, wg, wu, "swiglu")  # gate = -100 => silu ~ 0
    assert np.all(out_neg == 0.0)
    out_g = kernel(x, wg, wu, "geglu")
    assert np.all(np.isfinite(out_g))
    np.testing.assert_allclose(out_g, 100.0 * 50.0, rtol=1e-5)


def test_gpu_rows_are_independent(kernel):
    rng = np.random.default_rng(9)
    m, n, k = 40, 16, 24
    x, wg, wu = _rand(rng, m, k, n)
    base = kernel(x, wg, wu, "swiglu")
    x2 = x.copy()
    x2[13] = rng.standard_normal(k).astype(np.float32) * 3.0
    out2 = kernel(x2, wg, wu, "swiglu")
    mask = np.ones(m, dtype=bool)
    mask[13] = False
    np.testing.assert_array_equal(out2[mask], base[mask])
    assert not np.allclose(out2[13], base[13])


def test_gpu_matches_explicit_two_gemm_pipeline(kernel):
    """The fused kernel equals gate-GEMM -> up-GEMM -> silu*up done unfused."""
    rng = np.random.default_rng(10)
    m, n, k = 48, 64, 96
    x, wg, wu = _rand(rng, m, k, n, scale=0.1)
    fused = kernel(x, wg, wu, "swiglu")
    gate = x @ wg.T
    up = x @ wu.T
    unfused = (gate / (1.0 + np.exp(-gate))) * up
    np.testing.assert_allclose(fused, unfused, rtol=1e-4, atol=1e-4)


def test_gpu_launch_counter_single_dispatch(driver, kernel):
    """Instrumented driver confirms one cuLaunchKernel per fused call."""
    launches = []
    real_launch = driver.launch

    def spy(fn, *args, **kwargs):
        launches.append(args[:2])
        return real_launch(fn, *args, **kwargs)

    driver.launch = spy
    try:
        rng = np.random.default_rng(11)
        x, wg, wu = _rand(rng, 12, 20, 10)
        out = kernel(x, wg, wu, "swiglu")
    finally:
        driver.launch = real_launch
    assert len(launches) == 1
    assert launches[0][0] == ((10 + 7) // 8, (12 + 31) // 32)
    np.testing.assert_allclose(out, fg.reference(x, wg, wu, "swiglu"), rtol=2e-4, atol=2e-4)


def test_gpu_non_contiguous_inputs_handled(kernel):
    rng = np.random.default_rng(12)
    x, wg, wu = _rand(rng, 10, 14, 6)
    x_nc = np.asfortranarray(x)
    wg_nc = np.asfortranarray(wg)
    wu_nc = np.asfortranarray(wu)
    out = kernel(x_nc, wg_nc, wu_nc, "swiglu")
    np.testing.assert_allclose(out, fg.reference(x, wg, wu, "swiglu"), rtol=2e-4, atol=2e-4)


def test_gpu_repeated_calls_are_deterministic(kernel):
    rng = np.random.default_rng(13)
    x, wg, wu = _rand(rng, 20, 30, 12)
    first = kernel(x, wg, wu, "swiglu")
    for _ in range(4):
        np.testing.assert_array_equal(kernel(x, wg, wu, "swiglu"), first)


def test_gpu_realistic_mlp_projection(kernel):
    """Sanity check at a real MLP shape plus timing report."""
    import time

    rng = np.random.default_rng(14)
    m, n, k = 64, 512, 512
    x, wg, wu = _rand(rng, m, k, n, scale=0.05)
    start = time.perf_counter()
    out = kernel(x, wg, wu, "swiglu")
    elapsed = time.perf_counter() - start
    ref = fg.reference(x, wg, wu, "swiglu")
    np.testing.assert_allclose(out, ref, rtol=5e-4, atol=5e-4)
    assert elapsed < 5.0
