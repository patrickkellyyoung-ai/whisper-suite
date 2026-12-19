"""Tests for the batched Q4_K / Q8_0 matmul dispatcher (ATLAS3-128)."""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import batched_quant_mm as bq  # noqa: E402
import q4k_unpack as q4  # noqa: E402
import q8_0_unpack as q8  # noqa: E402


def q8_matrix(rows, cols, seed=0):
    rng = np.random.default_rng(seed)
    src = rng.standard_normal((rows, cols)).astype(np.float32)
    raw = q8.quantize_q8_0(src)
    return bq.QuantMatrix.from_bytes("q8_0", raw, rows, cols), src


def q4_matrix(rows, cols, seed=1):
    rng = np.random.default_rng(seed)
    n_blocks = rows * cols // 256
    raw = b"".join(
        q4._pack_block(float(rng.uniform(0.01, 0.2)), float(rng.uniform(0.0, 0.05)),
                       rng.integers(0, 64, 8), rng.integers(0, 64, 8),
                       rng.integers(0, 16, 256))
        for _ in range(n_blocks))
    return bq.QuantMatrix.from_bytes("q4_k", raw, rows, cols), raw


# ---- plan: which path each batch takes ------------------------------------------------

def test_single_request_is_matvec():
    assert bq.plan(1) == [("matvec", 1)]


def test_small_batch_is_one_gemm():
    assert bq.plan(3) == [("gemm", 3)]


def test_batch_is_split_at_max_batch():
    assert bq.plan(10, max_batch=4) == [("gemm", 4), ("gemm", 4), ("gemm", 2)]


def test_trailing_single_request_runs_as_matvec():
    assert bq.plan(5, max_batch=4) == [("gemm", 4), ("matvec", 1)]


def test_zero_requests_plan_is_empty():
    assert bq.plan(0) == []


def test_plan_covers_every_request_exactly_once():
    for n in range(0, 40):
        for mb in (1, 2, 3, 8):
            assert sum(size for _, size in bq.plan(n, mb)) == n


def test_plan_rejects_bad_arguments():
    with pytest.raises(bq.DispatchError):
        bq.plan(-1)
    with pytest.raises(bq.DispatchError):
        bq.plan(3, max_batch=0)


# ---- weight construction ----------------------------------------------------------------

def test_q8_matrix_dequantises_close_to_source():
    W, src = q8_matrix(4, 64)
    assert np.max(np.abs(W.weights - src)) < 0.05


def test_q8_matrix_matches_project_decoder():
    rng = np.random.default_rng(3)
    src = rng.standard_normal((3, 32)).astype(np.float32)
    raw = q8.quantize_q8_0(src)
    W = bq.QuantMatrix.from_bytes("q8_0", raw, 3, 32)
    np.testing.assert_array_equal(W.weights, q8.dequantize_q8_0_rows(raw, 3, 32))


def test_q4k_matrix_matches_project_decoder():
    W, raw = q4_matrix(2, 256)
    np.testing.assert_allclose(W.weights.reshape(-1), q4.unpack_q4k(raw, 2), rtol=0, atol=0)


def test_q8_cols_must_be_multiple_of_32():
    with pytest.raises(bq.DispatchError, match="multiple"):
        bq.QuantMatrix.from_bytes("q8_0", b"\x00" * 34, 1, 33)


def test_q4k_cols_must_be_multiple_of_256():
    with pytest.raises(bq.DispatchError, match="multiple"):
        bq.QuantMatrix.from_bytes("q4_k", b"\x00" * 144, 1, 128)


def test_unsupported_kind_rejected():
    with pytest.raises(bq.DispatchError, match="unsupported"):
        bq.QuantMatrix.from_bytes("q6_k", b"", 1, 32)


def test_short_buffer_rejected():
    with pytest.raises(ValueError):
        bq.QuantMatrix.from_bytes("q4_k", b"\x00" * 10, 1, 256)


# ---- dispatch numerics ----------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 5, 8, 9, 17])
def test_q8_dispatch_matches_float64_reference(n):
    W, _ = q8_matrix(6, 64, seed=n)
    X = np.random.default_rng(n + 100).standard_normal((n, 64)).astype(np.float32)
    ref = X.astype(np.float64) @ W.weights.astype(np.float64).T
    np.testing.assert_allclose(bq.dispatch(W, X), ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("n", [1, 3, 8, 11])
def test_q4k_dispatch_matches_float64_reference(n):
    W, _ = q4_matrix(4, 256, seed=n)
    X = np.random.default_rng(n + 200).standard_normal((n, 256)).astype(np.float32)
    ref = X.astype(np.float64) @ W.weights.astype(np.float64).T
    np.testing.assert_allclose(bq.dispatch(W, X), ref, rtol=1e-4, atol=1e-4)


def test_batched_rows_equal_single_request_results():
    W, _ = q4_matrix(5, 256, seed=7)
    X = np.random.default_rng(8).standard_normal((6, 256)).astype(np.float32)
    batched = bq.dispatch(W, X)
    for i in range(6):
        single = bq.dispatch(W, X[i])[0]
        np.testing.assert_allclose(batched[i], single, rtol=1e-5, atol=1e-6)


def test_result_is_independent_of_max_batch():
    W, _ = q8_matrix(4, 64, seed=9)
    X = np.random.default_rng(10).standard_normal((9, 64)).astype(np.float32)
    a = bq.dispatch(W, X, max_batch=8)
    b = bq.dispatch(W, X, max_batch=2)
    np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_1d_input_gives_one_row():
    W, _ = q8_matrix(3, 32)
    out = bq.dispatch(W, np.ones(32, dtype=np.float32))
    assert out.shape == (1, 3)


def test_output_shape_is_n_by_rows():
    W, _ = q8_matrix(7, 64)
    assert bq.dispatch(W, np.zeros((4, 64), np.float32)).shape == (4, 7)


def test_zero_batch_gives_empty_output():
    W, _ = q8_matrix(3, 32)
    assert bq.dispatch(W, np.zeros((0, 32), np.float32)).shape == (0, 3)


def test_wrong_width_rejected():
    W, _ = q8_matrix(3, 32)
    with pytest.raises(bq.DispatchError, match="shape"):
        bq.dispatch(W, np.zeros((2, 31), np.float32))


def test_rank_three_input_rejected():
    W, _ = q8_matrix(3, 32)
    with pytest.raises(bq.DispatchError):
        bq.dispatch(W, np.zeros((1, 1, 32), np.float32))


def test_dispatch_is_deterministic():
    W, _ = q4_matrix(4, 256, seed=11)
    X = np.random.default_rng(12).standard_normal((5, 256)).astype(np.float32)
    np.testing.assert_array_equal(bq.dispatch(W, X), bq.dispatch(W, X))


# ---- request batching -----------------------------------------------------------------------

def test_batch_requests_returns_results_in_request_order():
    W, _ = q8_matrix(4, 64, seed=13)
    vecs = [np.random.default_rng(i).standard_normal(64).astype(np.float32) for i in range(5)]
    outs = bq.batch_requests(W, vecs)
    assert len(outs) == 5
    for i, v in enumerate(vecs):
        np.testing.assert_allclose(outs[i], W.weights @ v, rtol=1e-4, atol=1e-4)


def test_batch_requests_empty_list():
    W, _ = q8_matrix(4, 64)
    assert bq.batch_requests(W, []) == []


def test_batch_requests_single_request():
    W, _ = q8_matrix(4, 64)
    v = np.ones(64, np.float32)
    (out,) = bq.batch_requests(W, [v])
    np.testing.assert_allclose(out, W.weights @ v, rtol=1e-4, atol=1e-4)


def test_batch_requests_accepts_column_vectors():
    W, _ = q8_matrix(4, 64)
    v = np.ones((64, 1), np.float32)
    (out,) = bq.batch_requests(W, [v])
    assert out.shape == (4,)


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-128-R2 PASS")
    raise SystemExit(code)
