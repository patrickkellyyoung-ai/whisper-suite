"""Lower straight-line typed tensor functions to executable Whisper IR."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.unified_parser import Binary, FnDecl, Let, Name, Return
from whisper_lang.ir.wir import Instruction, Operand
from whisper_lang.stdlib.tensor import Tensor
from whisper_lang.v2_ai.cpu_tensor_rt import execute_cpu
from whisper_lang.v2_ai.tensor_syntax import TensorTypeSyntax
from whisper_lang.v2_ai.tensor_typecheck import infer_tensor_binary, parse_tensor_annotation

OPS = {"+": "add", "-": "sub", "*": "mul", "/": "div", "@": "matmul"}


@dataclass(frozen=True)
class TensorIR:
    parameters: tuple[tuple[str, TensorTypeSyntax], ...]
    instructions: tuple[Instruction, ...]

    def run_cpu(self, arguments: dict[str, Tensor]) -> Tensor:
        if set(arguments) != {name for name, _ in self.parameters}:
            raise ValueError("Tensor IR arguments must exactly match function parameters")
        registers = dict(arguments)
        bindings: dict[str, int] = {}
        for name, spec in self.parameters:
            shape = arguments[name].shape
            if len(shape) != len(spec.shape):
                raise ValueError(f"{name}: expected rank {len(spec.shape)}, got {len(shape)}")
            for expected, size in zip(spec.shape, shape):
                if expected == "?":
                    continue
                match = expected if isinstance(expected, int) else bindings.setdefault(expected, size)
                if size != match:
                    raise ValueError(f"{name}: dimension {expected} expects {match}, got {size}")
        for instruction in self.instructions:
            inputs = [registers[operand.name] for operand in instruction.args]
            if instruction.op == "ret":
                return inputs[0]
            assert instruction.result is not None
            if instruction.op == "tensor.const":
                result = Tensor(instruction.attrs["values"], shape=instruction.attrs["shape"])
            elif instruction.op in ("tensor.mul_add", "tensor.add_mul"):
                product = execute_cpu("mul", *inputs[:2])
                addend = inputs[2]
                pair = (product, addend) if instruction.op == "tensor.mul_add" else (addend, product)
                result = execute_cpu("add", *pair)
            else:
                result = execute_cpu(instruction.op.removeprefix("tensor."), *inputs)
            registers[instruction.result.name] = result
        raise ValueError("Tensor IR does not end in a return")


def lower_tensor_function(function: FnDecl) -> TensorIR:
    """Lower tensor parameters, immutable aliases and a final return expression."""
    parameters = []
    scope: dict[str, tuple[Operand, TensorTypeSyntax]] = {}
    instructions: list[Instruction] = []
    for parameter in function.params:
        spec = parse_tensor_annotation(parameter.type or "")
        if spec is None or parameter.name in scope:
            raise ValueError(f"Expected a unique tensor parameter: {parameter.name}")
        parameters.append((parameter.name, spec))
        scope[parameter.name] = (Operand(parameter.name), spec)

    def lower(expression) -> tuple[Operand, TensorTypeSyntax]:
        if isinstance(expression, Name) and expression.ident in scope:
            return scope[expression.ident]
        if not isinstance(expression, Binary) or expression.op not in OPS:
            raise ValueError(f"Unsupported tensor expression: {expression!r}")
        left, left_type = lower(expression.left)
        right, right_type = lower(expression.right)
        result_type = infer_tensor_binary(expression.op, left_type, right_type)
        result = Operand(f"tensor.{len(instructions)}")
        instructions.append(Instruction(
            f"tensor.{OPS[expression.op]}", result, (left, right),
            attrs={"element": result_type.element, "shape": list(result_type.shape)},
        ))
        return result, result_type

    body = function.body.body if function.body is not None else []
    if not body or not isinstance(body[-1], Return):
        raise ValueError("Tensor function must end with a return")
    for step in body[:-1]:
        if not isinstance(step, Let) or step.mutable or step.name in scope:
            raise ValueError("Only unique immutable bindings may precede the tensor return")
        binding = lower(step.value)
        if step.type is not None and parse_tensor_annotation(step.type) != binding[1]:
            raise ValueError(f"{step.name}: inferred {binding[1]}, not {step.type}")
        scope[step.name] = binding
    result, inferred = lower(body[-1].value)
    if function.return_type and parse_tensor_annotation(function.return_type) != inferred:
        raise ValueError(f"Return annotation {function.return_type} does not match inferred {inferred}")
    instructions.append(Instruction("ret", args=(result,)))
    return TensorIR(tuple(parameters), tuple(instructions))


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_003_tensor_ir.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-003-R2 TENSOR IR PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
