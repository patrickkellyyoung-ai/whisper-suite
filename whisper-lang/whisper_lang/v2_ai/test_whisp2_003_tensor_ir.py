"""Compile real Whisper source to tensor IR and execute it on CPU."""
import pytest

from tensor_ir import lower_tensor_function
from whisper_lang.frontend.unified_parser import parse_module
from whisper_lang.stdlib.tensor import Tensor


SOURCE = (
    "fn dense(x: tensor<f64, [N, 2]>, weights: tensor<f64, [2, 2]>, bias: tensor<f64, [2]>) "
    "-> tensor<f64, [N, 2]> { return x @ weights + bias }"
)


def test_compiled_dense_layer_orders_matmul_before_broadcast_add():
    plan = lower_tensor_function(parse_module(SOURCE).items[0])
    assert [op.op for op in plan.instructions] == ["tensor.matmul", "tensor.add", "ret"]
    assert plan.instructions[1].attrs["shape"] == ["N", 2]
    output = plan.run_cpu({
        "x": Tensor([[1, 2], [4, -1]]),
        "weights": Tensor([[3, 0], [1, 5]]),
        "bias": Tensor([-1, 2]),
    })
    assert output.to_numpy().tolist() == [[4.0, 12.0], [10.0, -3.0]]


def test_invalid_runtime_shape_is_rejected_before_kernel_dispatch():
    plan = lower_tensor_function(parse_module(SOURCE).items[0])
    with pytest.raises(ValueError, match="weights: dimension 2 expects 2, got 3"):
        plan.run_cpu({"x": Tensor([[1, 2]]), "weights": Tensor([[1, 2, 3], [4, 5, 6]]),
                      "bias": Tensor([0, 0])})


def test_wrong_return_annotation_fails_during_lowering():
    invalid = SOURCE.replace("-> tensor<f64, [N, 2]>", "-> tensor<f64, [N, 3]>")
    with pytest.raises(ValueError, match="does not match inferred"):
        lower_tensor_function(parse_module(invalid).items[0])
