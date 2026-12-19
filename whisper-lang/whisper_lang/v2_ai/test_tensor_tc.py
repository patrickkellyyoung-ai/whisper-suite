"""WHISP2-027-R2: tensor typechecking and shape-inference regressions."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.unified_parser import parse_module
from whisper_lang.stdlib.tensor import Tensor
from whisper_lang.v2_ai.tensor_ir import lower_tensor_function
from whisper_lang.v2_ai.tensor_syntax import TensorTypeSyntax
from whisper_lang.v2_ai.tensor_typecheck import TensorTypeError, infer_tensor_binary


def test_static_broadcast_matches_independent_runtime_shapes():
    shapes = [(), (0,), (1,), (2,), (0, 1), (2, 1), (1, 2), (3, 1, 2)]
    for left, right in itertools.product(shapes, repeat=2):
        a = TensorTypeSyntax("f64", left)
        b = TensorTypeSyntax("f64", right)
        try:
            expected = np.broadcast_shapes(left, right)
        except ValueError:
            with pytest.raises(TensorTypeError, match="cannot broadcast"):
                infer_tensor_binary("+", a, b)
        else:
            assert infer_tensor_binary("+", a, b).shape == expected


def test_vector_promotion_and_batched_matmul_match_numpy():
    pairs = [
        ((3,), (3, 4)), ((4, 3), (3,)), ((3,), (2, 1, 3, 4)),
        ((2, 1, 4, 3), (1, 5, 3, 6)), ((0, 3), (3, 4)),
    ]
    for a, b in pairs:
        expected = np.matmul(np.zeros(a), np.zeros(b)).shape
        left, right = TensorTypeSyntax("f64", a), TensorTypeSyntax("f64", b)
        assert infer_tensor_binary("@", left, right).shape == expected


def test_shared_symbol_is_checked_across_distinct_parameters():
    source = "fn sum(a: tensor<f64, [N, 1]>, b: tensor<f64, [N, 2]>) { return a + b }"
    plan = lower_tensor_function(parse_module(source).items[0])
    assert plan.run_cpu({"a": Tensor([[1], [2]]), "b": Tensor([[3, 4], [5, 6]])}).shape == (2, 2)
    with pytest.raises(ValueError, match="b: dimension N expects 2, got 1"):
        plan.run_cpu({"a": Tensor([[1], [2]]), "b": Tensor([[3, 4]])})


def test_type_inference_rejects_mixed_elements_even_for_compatible_shapes():
    with pytest.raises(TensorTypeError, match="f32 versus i32"):
        infer_tensor_binary("*", TensorTypeSyntax("f32", (2, 3)), TensorTypeSyntax("i32", (3,)))


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-027-R2 TENSOR REGRESSIONS PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
