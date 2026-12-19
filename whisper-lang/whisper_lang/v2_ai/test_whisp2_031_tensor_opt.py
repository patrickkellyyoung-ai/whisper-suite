import numpy as np
import pytest

from whisper_lang.frontend.unified_parser import parse_module
from whisper_lang.ir.wir import Instruction, Operand
from whisper_lang.stdlib.tensor import Tensor, TensorError
from whisper_lang.v2_ai.tensor_ir import TensorIR, lower_tensor_function
from whisper_lang.v2_ai.tensor_opt import optimize_tensor_ir, tensor_constant


def test_folds_constant_chain_and_removes_unused_inputs():
    a, b, intermediate, result = map(Operand, ("a", "b", "temp", "result"))
    plan = TensorIR((), (
        tensor_constant(a, Tensor([[1], [2]])),
        tensor_constant(b, Tensor([3, 5])),
        Instruction("tensor.mul", intermediate, (a, b)),
        Instruction("tensor.sub", result, (intermediate, a)),
        Instruction("ret", args=(result,)),
    ))
    optimized = optimize_tensor_ir(plan)
    assert [inst.op for inst in optimized.instructions] == ["tensor.const", "ret"]
    assert optimized.run_cpu({}).tolist() == plan.run_cpu({}).tolist() == [[2, 4], [4, 8]]
    assert len(optimize_tensor_ir(plan, fold_limit=2).instructions) == 5


@pytest.mark.parametrize(("expression", "opcode"), [("x * y + z", "mul_add"), ("z + (x * y)", "add_mul")])
def test_fuses_parsed_broadcast_multiply_add(expression, opcode):
    source = f"fn affine(x: tensor<f64, [2, 1]>, y: tensor<f64, [3]>, z: tensor<f64, [3]>) {{ return {expression} }}"
    plan = lower_tensor_function(parse_module(source).items[0])
    optimized = optimize_tensor_ir(plan)
    assert [inst.op for inst in optimized.instructions] == [f"tensor.{opcode}", "ret"]
    args = {"x": Tensor([[1], [-2]]), "y": Tensor([2, 4, 6]), "z": Tensor([1, 0, -1])}
    np.testing.assert_array_equal(optimized.run_cpu(args).to_numpy(), plan.run_cpu(args).to_numpy())
    assert optimized.run_cpu(args).tolist() == [[3, 4, 5], [-3, -8, -13]]


def test_preserves_shared_product_and_runtime_divide_by_zero():
    source = "fn sum(x: tensor<f64, [2]>) {\n let p = x * x\n return p + p\n}"
    plan = lower_tensor_function(parse_module(source).items[0])
    assert optimize_tensor_ir(plan).instructions == plan.instructions
    x, zero, result = map(Operand, ("x", "zero", "result"))
    failing = TensorIR((), (
        tensor_constant(x, Tensor([4])), tensor_constant(zero, Tensor([0])),
        Instruction("tensor.div", result, (x, zero)), Instruction("ret", args=(result,)),
    ))
    with pytest.raises(TensorError, match="division by zero"):
        optimize_tensor_ir(failing).run_cpu({})
