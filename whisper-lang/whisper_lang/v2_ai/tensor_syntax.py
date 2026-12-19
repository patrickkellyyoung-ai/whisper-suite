"""Parse the Whisper ``tensor<Element, [dimension, ...]>`` type constructor."""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.lexer import Span, Token


@dataclass(frozen=True)
class TensorTypeSyntax:
    element: str
    shape: tuple[int | str, ...]

    def __str__(self) -> str:
        return f"tensor<{self.element}, [{', '.join(map(str, self.shape))}]>"


class TensorSyntaxError(SyntaxError):
    def __init__(self, message: str, span: Span) -> None:
        super().__init__(message)
        self.span = span


def parse_tensor_tokens(tokens: Sequence[Token], start: int) -> tuple[TensorTypeSyntax, int]:
    """Consume one tensor type where the caller is positioned on its opening '<'."""
    cursor = start

    def current() -> Token:
        return tokens[min(cursor, len(tokens) - 1)]

    def take(text: str) -> None:
        nonlocal cursor
        token = current()
        if token.lexeme != text:
            raise TensorSyntaxError(f"expected {text!r} in tensor type, found {token.lexeme!r}", token.span)
        cursor += 1

    take("<")
    element = current()
    if element.kind not in {"IDENT", "KEYWORD"}:
        raise TensorSyntaxError("expected tensor element type name", element.span)
    cursor += 1
    take(",")
    take("[")
    shape: list[int | str] = []
    while current().lexeme != "]":
        dim = current()
        if dim.kind == "NUMBER" and re.fullmatch(r"[0-9]+", dim.lexeme):
            try:
                shape.append(int(dim.lexeme))
            except ValueError as exc:
                raise TensorSyntaxError("tensor dimension is too large", dim.span) from exc
        elif dim.kind == "IDENT" or dim.lexeme == "?":
            shape.append(dim.lexeme)
        else:
            raise TensorSyntaxError("expected nonnegative integer, dimension name, or '?' in tensor shape", dim.span)
        cursor += 1
        if current().lexeme != ",":
            break
        take(",")
    take("]")
    take(">")
    return TensorTypeSyntax(element.lexeme, tuple(shape)), cursor


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_001_tensor_syntax.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-001-R2 TENSOR SYNTAX PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
