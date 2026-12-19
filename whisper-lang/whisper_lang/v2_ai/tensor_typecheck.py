"""Static shape inference for Whisper tensor arithmetic and matmul."""
from __future__ import annotations

import sys
from itertools import zip_longest
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.lexer import LexerError, tokenize
from whisper_lang.v2_ai.tensor_syntax import TensorSyntaxError, TensorTypeSyntax, parse_tensor_tokens

Dim = int | str
Shape = tuple[Dim, ...]


class TensorTypeError(ValueError):
    """Tensor operands are provably ill-shaped or have incompatible types."""


def parse_tensor_annotation(annotation: str) -> TensorTypeSyntax | None:
    if not annotation.startswith("tensor<"):
        return None
    try:
        tokens = tokenize(annotation)
        spec, end = parse_tensor_tokens(tokens, 1)
    except (LexerError, TensorSyntaxError):
        return None
    return spec if tokens[end].kind in {"NEWLINE", "EOF"} else None


def broadcast_shape(left: Shape, right: Shape) -> Shape:
    result: list[Dim] = []
    for offset, (a, b) in enumerate(zip_longest(reversed(left), reversed(right), fillvalue=1), 1):
        if a == b or b == 1:
            result.append(a)
        elif a == 1:
            result.append(b)
        elif isinstance(a, int) and isinstance(b, int):
            raise TensorTypeError(f"cannot broadcast final axis {-offset}: {a} versus {b}")
        elif isinstance(a, int) or isinstance(b, int):
            result.append(a if isinstance(a, int) else b)
        else:
            result.append("?")
    return tuple(reversed(result))


def infer_tensor_binary(
    op: str, left: TensorTypeSyntax, right: TensorTypeSyntax
) -> TensorTypeSyntax:
    if left.element != right.element:
        raise TensorTypeError(f"element types must match: {left.element} versus {right.element}")
    a, b = left.shape, right.shape
    if op in {"+", "-", "*", "/"}:
        return TensorTypeSyntax(left.element, broadcast_shape(a, b))
    if op != "@":
        raise TensorTypeError(f"unsupported tensor operator {op!r}")
    if not a or not b:
        raise TensorTypeError("matmul requires operands with rank at least one")
    contraction_a = a[-1]
    contraction_b = b[-2] if len(b) >= 2 else b[0]
    if isinstance(contraction_a, int) and isinstance(contraction_b, int) and contraction_a != contraction_b:
        raise TensorTypeError(f"matmul contraction dimensions differ: {contraction_a} versus {contraction_b}")
    result = broadcast_shape(a[:-2], b[:-2])
    if len(a) >= 2:
        result += (a[-2],)
    if len(b) >= 2:
        result += (b[-1],)
    return TensorTypeSyntax(left.element, result)


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_002_tensor_typecheck.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-002-R2 TENSOR TYPECHECK PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
