"""Compile-time tensor shape diagnostics for parsed Whisper source."""
from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.lexer import Span
from whisper_lang.frontend.unified_parser import Binary, FnDecl, Let, Name, Return, parse_module
from whisper_lang.sema.typecheck import SourceSpan, StaticTypeChecker, TypeDiagnostic, TypeEnv
from whisper_lang.v2_ai.tensor_typecheck import parse_tensor_annotation


def _span(value: Span, source: str) -> SourceSpan:
    first_line = source[value.start:value.end].split("\n", 1)[0].rstrip("\r")
    return SourceSpan(value.line, value.col, value.col + max(1, len(first_line)))


def _expression(node, source: str) -> dict:
    if isinstance(node, Name):
        return {"kind": "var", "name": node.ident, "span": _span(node.span, source)}
    if isinstance(node, Binary):
        return {
            "kind": "binop", "op": node.op, "span": _span(node.span, source),
            "left": _expression(node.left, source), "right": _expression(node.right, source),
        }
    raise ValueError(f"Unsupported tensor expression: {type(node).__name__}")


def diagnose_tensor_source(source: str) -> list[TypeDiagnostic]:
    """Report source-backed diagnostics for straight-line typed tensor functions."""
    diagnostics = []
    for function in parse_module(source).items:
        if not isinstance(function, FnDecl) or not any(
            parse_tensor_annotation(param.type or "") is not None for param in function.params
        ):
            continue
        checker, env = StaticTypeChecker(), TypeEnv()
        env.vars.update({param.name: param.type or "unknown" for param in function.params})
        env.current_return_type = function.return_type
        for node in function.body.body:
            if isinstance(node, Let):
                checker.check_stmt(
                    {"kind": "let", "name": node.name, "type": node.type,
                     "value": _expression(node.value, source), "span": _span(node.span, source)},
                    env,
                )
            elif isinstance(node, Return):
                expression = _expression(node.value, source)
                if function.return_type:
                    checker.check_stmt(
                        {"kind": "return", "value": expression, "span": expression["span"]}, env
                    )
                else:
                    checker.check_expr(expression, env)
            else:
                raise ValueError(f"Unsupported tensor statement: {type(node).__name__}")
        diagnostics.extend(checker.diagnostics)
    return diagnostics


def render_diagnostic(source: str, diagnostic: TypeDiagnostic) -> str:
    location = diagnostic.span
    line = source.splitlines()[location.line - 1]
    start = location.col - 1
    width = max(1, (location.end_col or location.col + 1) - location.col)
    prefix = "".join("\t" if char == "\t" else " " for char in line[:start])
    return (
        f"{location.line}:{location.col}: {diagnostic.code}: {diagnostic.message}\n"
        f"{line}\n{prefix}{'^' * width}\n"
        f"expected: {diagnostic.expected}\nactual: {diagnostic.actual}"
    )


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_019_shape_diagnostics.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-019-R2 SHAPE DIAGNOSTICS PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
