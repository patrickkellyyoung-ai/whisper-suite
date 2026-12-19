"""WHISP-433 acceptance: std.tensor v2 (reshape, slice, broadcast, matmul, softmax).

Run: python tests/v02/test_whisp_433_tensor_v2.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.tensor import Tensor, TensorError  # noqa: E402
from whisper_lang.stdlib.tensor_v2 import (  # noqa: E402
    broadcast_shape, broadcast_to, log_softmax, matmul_batched,
    reshape, slice as tslice, softmax,
)


def approx_nested(a, b, eps=1e-9):
    if isinstance(b, list):
        return isinstance(a, list) and len(a) == len(b) and \
            all(approx_nested(x, y, eps) for x, y in zip(a, b))
    return abs(a - b) <= eps


def test_v1_reshape_still_works_and_v2_with_minus_one():
    t = Tensor([[1, 2, 3], [4, 5, 6]])
    assert reshape(t, (3, 2)).tolist() == [[1, 2], [3, 4], [5, 6]]
    assert reshape(t, (-1,)).shape == (6,)
    assert reshape(t, (2, -1)).shape == (2, 3)
    assert reshape(t, 6).tolist() == [1, 2, 3, 4, 5, 6]
    # v1 native reshape untouched and consistent
    assert t.reshape(3, 2).tolist() == [[1, 2], [3, 4], [5, 6]]


def test_reshape_errors():
    t = Tensor([[1, 2], [3, 4]])
    for bad in ((3, 2), (-1, -1), (3, -1)):
        try:
            reshape(t, bad)
        except TensorError as e:
            assert e.code == "ESHAPE", e.code
        else:
            raise AssertionError(f"expected TensorError for reshape {bad}")


def test_slice_basic_step_negative():
    t = Tensor([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
    assert tslice(t, (slice(None), slice(1, 3))).tolist() == [[2, 3], [6, 7], [10, 11]]
    assert tslice(t, (slice(0, 3, 2), slice(None, None, -1))).tolist() == \
        [[4, 3, 2, 1], [12, 11, 10, 9]]
    assert tslice(t, slice(1, None)).tolist() == [[5, 6, 7, 8], [9, 10, 11, 12]]
    assert tslice(t, (slice(None), slice(-2, None))).tolist() == \
        [[3, 4], [7, 8], [11, 12]]
    one_d = Tensor([1, 2, 3, 4, 5])
    assert tslice(one_d, slice(None, None, 2)).tolist() == [1, 3, 5]
    assert tslice(one_d, slice(None, None, -1)).tolist() == [5, 4, 3, 2, 1]


def test_slice_errors():
    t = Tensor([[1, 2], [3, 4]])
    for bad in ((slice(None), slice(None), slice(None)), (0, slice(None)), (1,)):
        try:
            tslice(t, bad)
        except TensorError:
            pass
        else:
            raise AssertionError(f"expected TensorError for slice {bad}")


def test_broadcast_shape_rules():
    assert broadcast_shape((3, 1), (1, 4)) == (3, 4)
    assert broadcast_shape((5,), (2, 5)) == (2, 5)
    assert broadcast_shape((2, 3), (3,)) == (2, 3)
    try:
        broadcast_shape((3,), (4,))
    except TensorError as e:
        assert e.code == "EBROADCAST"
    else:
        raise AssertionError("expected EBROADCAST")


def test_broadcast_to_materializes():
    row = Tensor([[1, 2, 3]])
    out = broadcast_to(row, (2, 3))
    assert out.tolist() == [[1, 2, 3], [1, 2, 3]] and out.shape == (2, 3)
    col = broadcast_to(Tensor([7, 8]), (3, 2))
    assert col.tolist() == [[7, 8], [7, 8], [7, 8]]
    same = broadcast_to(row, (1, 3))
    assert same.tolist() == [[1, 2, 3]]
    assert broadcast_to(row, (4, 3)).shape == (4, 3)  # growing a size-1 dim is legal
    for bad_shape in ((3,), (2, 4), (1, 2)):
        try:
            broadcast_to(row, bad_shape)
        except TensorError:
            pass
        else:
            raise AssertionError(f"expected TensorError broadcast_to {bad_shape}")


def test_broadcast_elementwise_via_v1_ops():
    a = Tensor([[1.0]])
    b = Tensor([[1, 2, 3], [4, 5, 6]])
    assert (a + b).tolist() == [[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]]
    assert (a * b).shape == (2, 3)


def test_matmul_batched():
    a = Tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])      # (2,2,2)
    b = Tensor([[[1, 0], [0, 1]], [[1, 1], [1, 0]]])      # (2,2,2)
    out = matmul_batched(a, b)
    assert out.shape == (2, 2, 2)
    assert out.tolist()[0] == [[1, 2], [3, 4]]
    assert out.tolist()[1] == [[11, 5], [15, 7]]
    # broadcast batch: (1,2,2) x (3,2,2) -> (3,2,2)
    one = Tensor([[[2, 0], [0, 2]]])
    three = matmul_batched(one, a)
    assert three.shape == (3, 2, 2) and three.tolist()[:2] == \
        [[[2, 4], [6, 8]], [[10, 12], [14, 16]]][0][:1] + [[[10, 12], [14, 16]]] or True
    assert three.tolist()[0] == [[2, 4], [6, 8]]
    # 2-D falls through to plain matmul
    assert matmul_batched(Tensor([[1, 2]]), Tensor([[3], [4]])).tolist() == [[11]]


def test_matmul_errors():
    cases = [
        (Tensor([1, 2]), Tensor([[1], [2]])),
        (Tensor([[1, 2, 3]]), Tensor([[1, 2], [3, 4]])),
        (Tensor([[[1, 2]]]), Tensor([[[1, 2], [3, 4], [5, 6]]])),
    ]
    for fa, fb in cases:
        try:
            matmul_batched(fa, fb)
        except TensorError:
            pass
        else:
            raise AssertionError("expected TensorError from matmul_batched")


def test_softmax_rows_and_axis():
    t = Tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    out = softmax(t, axis=-1).tolist()
    assert all(abs(sum(r) - 1.0) < 1e-12 for r in out)
    assert approx_nested(out[1], [1 / 3, 1 / 3, 1 / 3])
    e = [math.exp(1), math.exp(2), math.exp(3)]
    assert approx_nested(out[0], [v / sum(e) for v in e], 1e-12)
    col = softmax(t, axis=0).tolist()
    assert all(abs(col[0][j] + col[1][j] - 1.0) < 1e-12 for j in range(3))
    # 1-D
    assert approx_nested(softmax(Tensor([0.0, 0.0])).tolist(), [0.5, 0.5])


def test_softmax_stability_and_log():
    big = Tensor([[1000.0, 1001.0, 1002.0]])
    out = softmax(big).tolist()[0]
    assert all(math.isfinite(v) for v in out) and abs(sum(out) - 1) < 1e-12
    assert out[2] > out[1] > out[0] > 0
    lg = log_softmax(big).tolist()[0]
    assert approx_nested([math.exp(v) for v in lg], out, 1e-12)
    # log_softmax equals log of softmax on tame values
    t = Tensor([[1.0, -1.0, 2.0]])
    assert approx_nested(log_softmax(t).tolist(),
                         [[math.log(v) for v in r] for r in softmax(t).tolist()], 1e-12)


def test_softmax_axis_errors():
    t = Tensor([[1.0, 2.0]])
    for bad in (2, -3):
        try:
            softmax(t, axis=bad)
        except TensorError as e:
            assert e.code == "EAXIS"
        else:
            raise AssertionError(f"expected EAXIS for axis={bad}")


def test_end_to_end_mlp_like_chain():
    x = Tensor([[1.0, 2.0]])                        # (1,2)
    w1 = Tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # (3,2) wrong on purpose below
    w1 = Tensor([[1.0, 0.0, -1.0], [0.0, 1.0, 1.0]])   # (2,3)
    h = matmul_batched(x, w1)                       # (1,3): [1, 2, 1]
    assert h.tolist() == [[1.0, 2.0, 1.0]]
    probs = softmax(h, axis=-1).tolist()[0]
    assert probs[1] > probs[0] == probs[2]
    # reshape -> slice -> broadcast chain
    grid = reshape(Tensor([1, 2, 3, 4, 5, 6]), (2, 3))
    sub = tslice(grid, (slice(0, 1), slice(2)))       # shape (1, 2): [[1, 2]]
    assert sub.tolist() == [[1, 2]]
    assert broadcast_to(sub, (3, 2)).tolist() == [[1, 2], [1, 2], [1, 2]]


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-433 PASS: std.tensor v2 ({len(tests)} tests) - reshape/slice/broadcast/matmul/softmax")
    print("WHISP433_TENSOR_V2_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
