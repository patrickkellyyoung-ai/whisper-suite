"""Verify neural primitives against known values and shape edge cases."""
import math

import pytest

from std_nn_ops import EXPORTS, rmsnorm, rope
from whisper_lang.stdlib.tensor import Tensor, TensorError


def test_rmsnorm_weighting_zero_and_large_values():
    actual = rmsnorm(Tensor([[3, 4], [0, 0], [1e300, 1e300]]), Tensor([1, 2]), 0.5).tolist()
    expected_scale = math.sqrt(13)
    assert actual[0] == pytest.approx([3 / expected_scale, 8 / expected_scale])
    assert actual[1] == [0, 0]
    assert actual[2] == pytest.approx([1, 2])


def test_rope_reuses_positions_by_batch_and_preserves_vector_norm():
    values = Tensor([[[1, 0], [1, 0]], [[0, 2], [0, 2]]])
    output = rope(values, Tensor([0, 1])).tolist()
    assert output[0][0] == [1, 0] and output[1][0] == [0, 2]
    assert output[0][1] == pytest.approx([math.cos(1), math.sin(1)])
    assert output[1][1] == pytest.approx([-2 * math.sin(1), 2 * math.cos(1)])
    assert math.hypot(*output[1][1]) == pytest.approx(2)


def test_public_ops_stable_softmax_dot_and_invalid_shapes():
    assert float(EXPORTS["dot"](Tensor([1, -2]), Tensor([4, 3]))) == -2
    probs = EXPORTS["softmax"](Tensor([1000, 1000, 999])).tolist()
    assert probs == pytest.approx([1 / (2 + 1 / math.e)] * 2 + [1 / (2 * math.e + 1)])
    with pytest.raises(TensorError, match="nonnegative integers"):
        rope(Tensor([[1, 2]]), Tensor([0.5]))
    with pytest.raises(TensorError, match="one weight"):
        rmsnorm(Tensor([[1, 2]]), Tensor([1]))
