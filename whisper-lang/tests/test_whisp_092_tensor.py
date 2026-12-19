"""WHISP-092 acceptance tests: N-D tensor, matmul, reductions and NumPy interop.

Acceptance: "pytest tests/test_whisp_092_tensor.py verifies matmul and reductions against
reference."

Every numeric result is compared with an independent reference: a naive pure-Python triple loop
for matmul, and NumPy (when available) for reductions/broadcasting/transpose.  Interop is checked
for *behaviour* — writes through one object must appear in the other — not just for shape.
"""
import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from whisper_lang.stdlib import tensor as t
from whisper_lang.stdlib.tensor import Tensor, TensorError

np = pytest.importorskip("numpy")     # the interop half of the ticket requires NumPy


def naive_matmul(a, b):
    """Independent reference: triple loop over rows/cols/inner."""
    rows, inner, cols = len(a), len(b), len(b[0])
    return [[sum(a[r][k] * b[k][c] for k in range(inner)) for c in range(cols)] for r in range(rows)]


def assert_close(actual, expected, tol=1e-9):
    assert actual.shape == tuple(np.shape(expected)), (actual.shape, np.shape(expected))
    assert np.allclose(np.asarray(actual.tolist(), dtype=float), np.asarray(expected, dtype=float),
                       rtol=tol, atol=tol)


# ------------------------------------------------------------------------------ construction
def test_nested_construction_infers_shape_and_flat_order():
    a = Tensor([[1, 2, 3], [4, 5, 6]])
    assert a.shape == (2, 3) and a.ndim == 2 and a.size == 6
    assert a.strides == (3, 1)
    assert a.tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert a.flatten().tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

    cube = Tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
    assert cube.shape == (2, 2, 2) and cube.strides == (4, 2, 1)
    assert Tensor([], (0,)).shape == (0,)
    assert Tensor.full((), 5.0).item() == 5.0


def test_factories_match_numpy():
    assert_close(Tensor.zeros((2, 3)), np.zeros((2, 3)))
    assert_close(Tensor.ones((3,)), np.ones((3,)))
    assert_close(Tensor.full((2, 2), 7), np.full((2, 2), 7))
    assert_close(Tensor.arange(5), np.arange(5))
    assert_close(Tensor.arange(1.5, 6, 0.5), np.arange(1.5, 6, 0.5))
    assert_close(Tensor.eye(3), np.eye(3))
    assert_close(Tensor.eye(2, 4), np.eye(2, 4))
    assert Tensor.arange(0, 10, 3).tolist() == [0.0, 3.0, 6.0, 9.0]


def test_ragged_or_malformed_input_is_rejected():
    with pytest.raises(TensorError) as ei:
        Tensor([[1, 2], [3]])
    assert ei.value.code == "BAD_SHAPE"
    with pytest.raises(TensorError) as ei:
        Tensor([1, 2, 3], shape=(2, 2))
    assert ei.value.code == "BAD_SHAPE"
    with pytest.raises(TensorError) as ei:
        Tensor([1, "x"])
    assert ei.value.code == "BAD_TYPE"
    with pytest.raises(TensorError) as ei:
        Tensor.zeros((-1,))
    assert ei.value.code == "BAD_SHAPE"
    with pytest.raises(TensorError) as ei:
        Tensor([1, 2]).reshape(3)
    assert ei.value.code == "BAD_SHAPE"


# ------------------------------------------------------------------------------- matmul / dot
def test_matmul_matches_naive_reference_on_random_matrices():
    rng = random.Random(92092)
    for m, k, n in [(1, 1, 1), (2, 3, 4), (5, 4, 3), (7, 7, 2)]:
        a = [[round(rng.uniform(-4, 4), 3) for _ in range(k)] for _ in range(m)]
        b = [[round(rng.uniform(-4, 4), 3) for _ in range(n)] for _ in range(k)]
        ta, tb = Tensor(a), Tensor(b)
        product = ta @ tb
        assert product.shape == (m, n)
        assert_close(product, naive_matmul(a, b))
        assert_close(product, np.array(a) @ np.array(b))


def test_matmul_identity_and_vector_cases():
    a = Tensor([[1, 2, 3], [4, 5, 6]])
    assert_close(a @ Tensor.eye(3), a)
    assert_close(a.matmul(Tensor([1, 10, 100])), [321.0, 654.0])
    assert_close(a.matmul(Tensor([1, 10, 100])), np.array([[1, 2, 3], [4, 5, 6]]) @ np.array([1, 10, 100]))


def test_dot_follows_numpy_semantics():
    v1, v2 = Tensor([1, 2, 3]), Tensor([4, 5, 6])
    assert v1.dot(v2).tolist() == [32.0]
    assert v1.dot(v2).item() == 32.0 == float(np.dot([1, 2, 3], [4, 5, 6]))
    matrix = Tensor([[1, 2], [3, 4]])
    assert matrix.dot(Tensor([[1], [2]])).tolist() == [[5.0], [11.0]]
    assert_close(matrix.dot(Tensor([2, 1])), np.array([[1, 2], [3, 4]]) @ np.array([2, 1]))
    with pytest.raises(TensorError) as ei:
        v1.dot(Tensor([1, 2]))
    assert ei.value.code == "SHAPE_MISMATCH"
    assert (Tensor([[1, 2], [3, 4]]) @ Tensor([[1, 2, 3], [4, 5, 6]])).shape == (2, 3)


def test_matmul_rejects_bad_operands():
    with pytest.raises(TensorError) as ei:
        Tensor([1, 2]) @ Tensor([1, 2])                 # 1-D @ 1-D is a dot, not a matmul
    assert ei.value.code == "SHAPE_MISMATCH"
    with pytest.raises(TensorError) as ei:
        Tensor.zeros((2, 2)) @ Tensor.zeros((3, 2))
    assert ei.value.code == "SHAPE_MISMATCH"
    with pytest.raises(TensorError) as ei:
        Tensor.zeros((2, 2)).matmul([1, 2])
    assert ei.value.code == "BAD_TYPE"


# ------------------------------------------------------------------------------- broadcasting
def test_elementwise_broadcasting_matches_numpy():
    a = Tensor([[1, 2, 3], [4, 5, 6]])
    assert_close(a + 1, np.array(a.tolist()) + 1)
    assert_close(a * Tensor([10, 20, 30]), np.array(a.tolist()) * np.array([10, 20, 30]))
    assert_close(Tensor([[1], [2]]) + Tensor([[10, 20, 30]]),
                 np.array([[1], [2]]) + np.array([[10, 20, 30]]))
    assert_close(Tensor([1, 2, 3]).reshape(3, 1) - Tensor([1, 1, 1]),
                 np.array([[1], [2], [3]]) - np.array([[1, 1, 1]]))
    assert_close(-a, -np.array(a.tolist()))
    assert_close(abs(Tensor([-1.5, 2.5])), np.abs(np.array([-1.5, 2.5])))

    cube = Tensor.zeros((2, 1, 3)) + Tensor.ones((4, 3))
    assert cube.shape == (2, 4, 3)
    with pytest.raises(TensorError) as ei:
        Tensor.zeros((2, 3)) + Tensor.zeros((3, 2))
    assert ei.value.code == "SHAPE_MISMATCH"
    with pytest.raises(TensorError) as ei:
        Tensor([1, 2]) / Tensor([1, 0])
    assert ei.value.code == "BAD_VALUE"
    with pytest.raises(TensorError) as ei:
        Tensor([1, 2]) + "x"
    assert ei.value.code == "BAD_TYPE"


def test_map_and_map2():
    a = Tensor([[1, 4], [9, 16]])
    assert a.map(math.sqrt).tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert a.map2(Tensor([[1, 2], [3, 4]]), lambda x, y: x - y).tolist() == [[0.0, 2.0], [6.0, 12.0]]
    with pytest.raises(TensorError) as ei:
        a.map(3)
    assert ei.value.code == "BAD_TYPE"


# -------------------------------------------------------------------------------- reductions
def test_sum_and_mean_match_numpy_for_every_axis():
    data = [[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]]
    ten, ref = Tensor(data), np.array(data, dtype=float)
    assert ten.sum().item() == pytest.approx(ref.sum())
    assert_close(ten.sum(axis=0), ref.sum(axis=0))
    assert_close(ten.sum(axis=1), ref.sum(axis=1))
    assert_close(ten.sum(axis=2), ref.sum(axis=2))
    assert_close(ten.sum(axis=-1), ref.sum(axis=-1))
    assert ten.sum(axis=0, keepdims=True).shape == (1, 2, 3)
    assert_close(ten.sum(axis=0, keepdims=True), ref.sum(axis=0, keepdims=True))
    assert_close(ten.mean(), ref.mean())
    assert_close(ten.mean(axis=1), ref.mean(axis=1))
    assert_close(ten.mean(axis=(0, 2)), ref.mean(axis=(0, 2)))
    assert_close(ten.sum(axis=(0, 2)), ref.sum(axis=(0, 2)))


def test_max_min_argmax_and_prod_match_numpy():
    data = [[3, -1, 4], [1, 5, -9]]
    ten, ref = Tensor(data), np.array(data, dtype=float)
    assert ten.max().item() == ref.max() == 5
    assert ten.min().item() == ref.min() == -9
    assert ten.argmax() == int(ref.argmax()) == 4
    assert ten.argmin() == int(ref.argmin()) == 5
    assert_close(ten.max(axis=0), ref.max(axis=0))
    assert_close(ten.min(axis=1), ref.min(axis=1))
    assert ten.prod().item() == pytest.approx(ref.prod())
    with pytest.raises(TensorError) as ei:
        Tensor.zeros((2, 0)).max()
    assert ei.value.code == "BAD_SHAPE"


def test_errors_bad_axis_and_bad_type():
    ten = Tensor([[1, 2], [3, 4]])
    with pytest.raises(TensorError) as ei:
        ten.sum(axis=5)
    assert ei.value.code == "BAD_INDEX"
    with pytest.raises(TensorError) as ei:
        ten.sum(axis="x")
    assert ei.value.code == "BAD_TYPE"
    with pytest.raises(TensorError) as ei:
        Tensor.zeros((0,)).mean()
    assert ei.value.code == "BAD_SHAPE"


def test_compensated_summation_keeps_small_terms():
    # naive left-to-right addition loses the 1 here; Neumaier summation does not
    ten = Tensor([1e16, 1.0, -1e16])
    naive = 0.0
    for v in [1e16, 1.0, -1e16]:
        naive += v
    assert naive == 0.0
    assert ten.sum().item() == 1.0                       # exact, unlike float()'s left-to-right add
    assert ten.sum().item() == math.fsum([1e16, 1.0, -1e16])


def test_norm_matches_numpy():
    ten = Tensor([[3.0, 4.0], [0.0, 12.0]])
    assert ten.norm() == pytest.approx(np.linalg.norm(np.array(ten.tolist())))
    assert Tensor([3.0, 4.0]).norm() == pytest.approx(5.0)


# ------------------------------------------------------------------------------- shape ops
def test_reshape_is_a_view_and_transpose_matches_numpy():
    ten = Tensor.arange(6)
    grid = ten.reshape(2, 3)
    assert grid.shape == (2, 3) and grid.buffer().obj is ten.buffer().obj   # shared storage
    assert grid.reshape(-1).tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    assert grid.reshape(3, -1).shape == (3, 2)
    assert_close(grid.T, np.arange(6).reshape(2, 3).T)
    cube = Tensor.arange(24).reshape(2, 3, 4)
    assert_close(cube.transpose(2, 0, 1), np.arange(24).reshape(2, 3, 4).transpose(2, 0, 1))
    with pytest.raises(TensorError) as ei:
        grid.reshape(4, 2)
    assert ei.value.code == "BAD_SHAPE"
    with pytest.raises(TensorError) as ei:
        cube.transpose(0, 0, 1)
    assert ei.value.code == "BAD_SHAPE"


def test_indexing_slicing_and_iteration():
    ten = Tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    assert ten[0].tolist() == [1.0, 2.0, 3.0]
    assert ten[-1].tolist() == [7.0, 8.0, 9.0]
    assert ten[1][2] == 6.0
    assert ten[1, 0] == 4.0
    assert ten[(2, 2)] == 9.0
    assert ten[1:].tolist() == [[4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
    assert [row[0] for row in ten] == [1.0, 4.0, 7.0]
    assert len(ten) == 3 and ten.shape == (3, 3)
    with pytest.raises(TensorError) as ei:
        ten[3]
    assert ei.value.code == "BAD_INDEX"
    with pytest.raises(TensorError) as ei:
        ten[0, 5]
    assert ei.value.code == "BAD_INDEX"
    with pytest.raises(TensorError) as ei:
        ten[:, 0]
    assert ei.value.code == "BAD_TYPE"      # only int/slice indexing is supported
    with pytest.raises(TensorError) as ei:
        Tensor([1, 2]).item()
    assert ei.value.code == "BAD_SHAPE"


# --------------------------------------------------------------------- zero-copy NumPy interop
def test_from_numpy_shares_memory_in_both_directions():
    src = np.array([[1.5, 2.5], [3.5, 4.5]])
    ten = Tensor.from_numpy(src)
    assert ten.shape == (2, 2) and ten.tolist() == src.tolist()
    src[0, 1] = 99.0
    assert ten[0, 1] == 99.0                          # numpy -> tensor, no copy
    ten.buffer()[3] = -7.0
    assert src[1, 1] == -7.0                          # tensor -> numpy, no copy
    assert ten.buffer().obj is src


def test_to_numpy_shares_memory_and_keeps_shape():
    ten = Tensor([[1, 2, 3], [4, 5, 6]])
    arr = ten.to_numpy()
    assert arr.shape == (2, 3) and arr.dtype == np.float64
    assert np.array_equal(arr, np.array([[1, 2, 3], [4, 5, 6]], dtype=float))
    arr[0, 0] = 42.0
    assert ten[0, 0] == 42.0                          # view, not a copy
    assert ten.numpy() is not arr and np.array_equal(ten.numpy(), arr)
    assert Tensor.arange(4).reshape(2, 2).to_numpy().shape == (2, 2)


def test_round_trip_through_numpy_preserves_results():
    rng = np.random.default_rng(920)
    raw = rng.normal(size=(6, 5))
    ten = Tensor.from_numpy(raw)
    assert_close(ten.sum(axis=0), raw.sum(axis=0))
    assert_close(ten.mean(axis=1), raw.mean(axis=1))
    assert_close(ten @ Tensor.from_numpy(raw.T), raw @ raw.T)
    assert np.allclose(ten.to_numpy(), raw)


def test_non_float64_and_non_contiguous_inputs_are_converted_safely():
    ints = np.arange(6, dtype=np.int32).reshape(2, 3)
    ten = Tensor.from_numpy(ints)
    assert ten.dtype == "float64" and ten.tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]

    broken = np.arange(6, dtype=np.float64).reshape(2, 3).T       # F-contiguous view
    assert not broken.flags["C_CONTIGUOUS"]
    wrapped = Tensor.from_numpy(broken)
    assert wrapped.tolist() == broken.tolist()                    # copied, still correct

    readonly = np.array([1.0, 2.0, 3.0])
    readonly.setflags(write=False)
    ro = Tensor.from_numpy(readonly)
    assert ro.tolist() == [1.0, 2.0, 3.0]
    assert (ro + 1).tolist() == [2.0, 3.0, 4.0]                   # arithmetic copies before writing
    assert ro.tolist() == [1.0, 2.0, 3.0]


def test_allclose_helper():
    assert Tensor([[1.0, 2.0]]).allclose(Tensor([[1.0, 2.0 + 1e-12]]))
    assert not Tensor([[1.0, 2.0]]).allclose(Tensor([[1.0, 2.1]]))
    assert not Tensor([[1.0]]).allclose(Tensor([[1.0, 2.0]]))
    assert not Tensor([[1.0]]).allclose([[1.0]])


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-p", "no:cacheprovider"])
    if rc == 0:
        print("WHISP-092 PASS: matmul/reductions match naive loops and NumPy; buffers shared zero-copy")
    raise SystemExit(rc)
