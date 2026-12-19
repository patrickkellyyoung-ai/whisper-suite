"""Fold bounded tensor constants and fuse adjacent single-use mul/add IR."""
from __future__ import annotations

import sys
from collections import Counter
from math import prod
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.ir.wir import Instruction, Operand
from whisper_lang.stdlib.tensor import Tensor
from whisper_lang.v2_ai.cpu_tensor_rt import execute_cpu
from whisper_lang.v2_ai.tensor_ir import TensorIR


def tensor_constant(result: Operand, value: Tensor) -> Instruction:
    return Instruction("tensor.const", result, attrs={
        "shape": tuple(value.shape), "values": tuple(value.to_numpy().reshape(-1).tolist()),
    })


def optimize_tensor_ir(plan: TensorIR, *, fold_limit: int = 4096) -> TensorIR:
    """Keep ordered execution and floating-point rounding; do not reassociate."""
    import numpy as np

    if fold_limit < 0:
        raise ValueError("fold_limit must be nonnegative")
    constants: dict[str, Tensor] = {}
    folded = []
    for instruction in plan.instructions:
        result = instruction.result
        if result is not None and instruction.op == "tensor.const":
            constants[result.name] = Tensor(instruction.attrs["values"], shape=instruction.attrs["shape"])
        elif result is not None and instruction.op in {"tensor.add", "tensor.sub", "tensor.mul", "tensor.div"}:
            left, right = instruction.args
            if left.name in constants and right.name in constants:
                a, b = constants[left.name], constants[right.name]
                try:
                    shape = np.broadcast_shapes(a.shape, b.shape)
                except ValueError:
                    shape = None  # Keep incompatible operations for runtime diagnostics.
                if (
                    shape is not None and max(a.size, b.size, prod(shape)) <= fold_limit
                    and not (instruction.op == "tensor.div" and np.any(b.to_numpy() == 0))
                ):
                    try:
                        with np.errstate(all="raise"):
                            value = execute_cpu(instruction.op.removeprefix("tensor."), a, b)
                    except FloatingPointError:
                        pass  # Leave floating-point warnings and exceptions to execution.
                    else:
                        literal = tensor_constant(result, value)
                        instruction = Instruction(
                            literal.op, result, ty=instruction.ty, attrs={**instruction.attrs, **literal.attrs}
                        )
                        constants[result.name] = value
        folded.append(instruction)

    uses = Counter(arg.name for inst in folded for arg in inst.args)
    fused: list[Instruction] = []
    for instruction in folded:
        if fused and instruction.op == "tensor.add":
            previous = fused[-1]
            left, right = instruction.args
            if previous.op == "tensor.mul" and previous.result is not None:
                name = previous.result.name
                if uses[name] == 1 and name in (left.name, right.name):
                    product_first = left.name == name
                    fused[-1] = Instruction(
                        "tensor.mul_add" if product_first else "tensor.add_mul",
                        instruction.result, (*previous.args, right if product_first else left),
                        instruction.ty, instruction.attrs,
                    )
                    continue
        fused.append(instruction)

    # Folded operands no longer need to be materialized if there are no reads.
    live = {arg.name for inst in fused if inst.op != "tensor.const" for arg in inst.args}
    return TensorIR(plan.parameters, tuple(
        inst for inst in fused
        if inst.op != "tensor.const" or inst.result is None or inst.result.name in live
    ))


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_031_tensor_opt.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-031-R2 TENSOR OPT PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
