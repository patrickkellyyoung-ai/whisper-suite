"""Exercise real CPU kernels with Whisper tensor inputs and known results."""
import pytest

from cpu_tensor_rt import execute_cpu
from whisper_lang.stdlib.tensor import Tensor, TensorError


def test_cpu_broadcast_does_not_mutate_shared_input():
    left = Tensor([[1.0, 3.0], [5.0, 7.0]])
    right = Tensor([2.0, 4.0])
    assert execute_cpu("add", left, right).to_numpy().tolist() == [[3.0, 7.0], [7.0, 11.0]]
    assert execute_cpu("sub", left, 1.0).to_numpy().tolist() == [[0.0, 2.0], [4.0, 6.0]]
    assert left.to_numpy().tolist() == [[1.0, 3.0], [5.0, 7.0]]


def test_batched_matmul_matches_independent_manual_values():
    left = Tensor([[[1, 2]], [[3, 4]]])
    weights = Tensor([[2, 0, 1], [1, -3, 2]])
    assert execute_cpu("matmul", left, weights).to_numpy().tolist() == [
        [[4.0, -6.0, 5.0]], [[10.0, -12.0, 11.0]]
    ]
    scalar = execute_cpu("matmul", Tensor([1, 3]), Tensor([2, 4]))
    assert scalar.shape == () and float(scalar) == 14.0


def test_empty_result_keeps_rank_and_bad_operands_report_stable_errors():
    empty = Tensor([], shape=(0, 3))
    result = execute_cpu("mul", empty, Tensor([1, 2, 3]))
    assert result.shape == (0, 3) and result.size == 0
    with pytest.raises(TensorError, match="SHAPE_MISMATCH"):
        execute_cpu("matmul", Tensor([1, 2]), Tensor([3]))
    with pytest.raises(TensorError, match="BAD_VALUE"):
        execute_cpu("div", Tensor([1]), Tensor([0]))
    with pytest.raises(TensorError, match="BAD_OP"):
        execute_cpu("unsupported", Tensor([1]), 2)
