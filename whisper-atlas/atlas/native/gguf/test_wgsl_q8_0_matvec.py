"""Tests for the WGSL fused Q8_0 matvec (ATLAS3-016).

GPU tests run the shader on a real wgpu adapter and compare against the numpy
oracle. They skip only when no adapter is enumerable; the oracle and
validation tests always run.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import wgsl_q8_0_matvec as m  # noqa: E402

needs_gpu = pytest.mark.skipif(not m.gpu_available(), reason="no wgpu adapter available")


def make_case(rows, cols, seed=0):
    rng = np.random.default_rng(seed)
    blocks = rows * (cols // 32)
    scales = rng.uniform(0.001, 0.05, blocks).astype(np.float32)
    quants = rng.integers(-128, 128, (rows, cols)).astype(np.int8)
    x = rng.standard_normal(cols).astype(np.float32)
    return scales, quants, x


def tolerance(scales, quants, x, rows, cols):
    # Float32 accumulation error scales with the magnitude of the summed terms.
    bound = (np.abs(quants.astype(np.float32)) * np.abs(x)[None, :]).sum(axis=1)
    return 1e-5 * float(np.max(np.abs(scales)) * bound.max()) + 1e-6


# ---- oracle ------------------------------------------------------------------

def test_oracle_hand_computed_single_block():
    quants = np.arange(32, dtype=np.int8).reshape(1, 32)
    scales = np.array([0.5], dtype=np.float32)
    x = np.ones(32, dtype=np.float32)
    out = m.matvec_reference(scales, quants, x, rows=1, cols=32)
    assert out[0] == pytest.approx(0.5 * sum(range(32)))


def test_oracle_two_blocks_apply_separate_scales():
    quants = np.ones((1, 64), dtype=np.int8)
    scales = np.array([2.0, 3.0], dtype=np.float32)
    x = np.ones(64, dtype=np.float32)
    out = m.matvec_reference(scales, quants, x, rows=1, cols=64)
    assert out[0] == pytest.approx(2.0 * 32 + 3.0 * 32)


def test_oracle_zero_vector_gives_zero():
    scales, quants, _ = make_case(3, 64)
    out = m.matvec_reference(scales, quants, np.zeros(64), rows=3, cols=64)
    assert np.all(out == 0.0)


def test_oracle_matches_dense_float_matmul():
    scales, quants, x = make_case(5, 96, seed=3)
    dense = (quants.reshape(5, 3, 32).astype(np.float32) * scales.reshape(5, 3)[:, :, None]).reshape(5, 96)
    expected = dense @ x
    np.testing.assert_allclose(m.matvec_reference(scales, quants, x, 5, 96), expected, rtol=1e-5)


# ---- validation --------------------------------------------------------------

def test_cols_must_be_multiple_of_32():
    scales, quants, x = make_case(2, 64)
    with pytest.raises(m.MatVecError, match="multiple of 32"):
        m.matvec_reference(scales, quants[:, :48], x[:48], rows=2, cols=48)


def test_vector_length_must_match_cols():
    scales, quants, _ = make_case(2, 64)
    with pytest.raises(m.MatVecError, match="expected 64"):
        m.matvec_reference(scales, quants, np.ones(32), rows=2, cols=64)


def test_gpu_path_validates_before_touching_device():
    scales, quants, _ = make_case(2, 64)
    with pytest.raises(m.MatVecError):
        m.matvec_gpu(scales, quants, np.ones(10), rows=2, cols=64)


def test_expand_reshapes_scales_per_row():
    scales, quants, _ = make_case(4, 96)
    s, q, bpr = m.expand_q8_0(scales, quants, 4, 96)
    assert s.shape == (4, 3)
    assert q.shape == (4, 96)
    assert q.dtype == np.int32
    assert bpr == 3


def test_shader_source_has_expected_structure():
    src = m.WGSL_SOURCE
    assert "@compute @workgroup_size(64)" in src
    assert "fn main(" in src
    assert "workgroupBarrier()" in src
    assert "var<workgroup> partial" in src
    assert "@binding(4) var<uniform> params" in src


def test_gpu_availability_probe_returns_bool():
    assert isinstance(m.gpu_available(), bool)


# ---- real GPU ----------------------------------------------------------------

@needs_gpu
def test_gpu_single_block_matches_oracle():
    scales, quants, x = make_case(1, 32, seed=11)
    gpu = m.matvec_gpu(scales, quants, x, 1, 32)
    ref = m.matvec_reference(scales, quants, x, 1, 32)
    np.testing.assert_allclose(gpu, ref, atol=tolerance(scales, quants, x, 1, 32))


@needs_gpu
def test_gpu_small_matrix_matches_oracle():
    scales, quants, x = make_case(4, 96, seed=1)
    gpu = m.matvec_gpu(scales, quants, x, 4, 96)
    ref = m.matvec_reference(scales, quants, x, 4, 96)
    np.testing.assert_allclose(gpu, ref, atol=tolerance(scales, quants, x, 4, 96))


@needs_gpu
def test_gpu_more_blocks_than_threads_exercises_strided_loop():
    # 200 blocks per row > 64 threads: each thread walks several blocks.
    scales, quants, x = make_case(3, 200 * 32, seed=5)
    gpu = m.matvec_gpu(scales, quants, x, 3, 200 * 32)
    ref = m.matvec_reference(scales, quants, x, 3, 200 * 32)
    np.testing.assert_allclose(gpu, ref, atol=tolerance(scales, quants, x, 3, 200 * 32))


@needs_gpu
def test_gpu_many_rows_each_gets_its_own_output():
    scales, quants, x = make_case(129, 64, seed=9)
    gpu = m.matvec_gpu(scales, quants, x, 129, 64)
    ref = m.matvec_reference(scales, quants, x, 129, 64)
    assert gpu.shape == (129,)
    np.testing.assert_allclose(gpu, ref, atol=tolerance(scales, quants, x, 129, 64))


@needs_gpu
def test_gpu_identity_like_input_returns_exact_row_values():
    rows, cols = 2, 32
    quants = np.zeros((rows, cols), dtype=np.int8)
    quants[0, 0] = 4
    quants[1, 5] = -3
    scales = np.array([0.25, 0.5], dtype=np.float32)
    x = np.ones(cols, dtype=np.float32)
    gpu = m.matvec_gpu(scales, quants, x, rows, cols)
    np.testing.assert_allclose(gpu, [1.0, -1.5], atol=1e-6)


@needs_gpu
def test_gpu_zero_scale_rows_are_zero():
    scales = np.zeros(2, dtype=np.float32)
    quants = np.full((1, 64), 100, dtype=np.int8)
    x = np.ones(64, dtype=np.float32)
    gpu = m.matvec_gpu(scales, quants, x, 1, 64)
    assert gpu[0] == 0.0


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-016-R2 PASS")
    raise SystemExit(code)
