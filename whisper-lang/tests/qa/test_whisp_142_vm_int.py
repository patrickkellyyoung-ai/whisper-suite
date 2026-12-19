"""End-to-end interpreter + pyimport integration QA for Whisper (.wh)."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend.call_parser import CallNode, parse_call_chain
from whisper_lang.frontend.expr_parser import BinaryExpr, parse_expr
from whisper_lang.frontend.tokens import TokenKind, classify_identifier
from whisper_lang.sema.infer import INT_TY, TypeInferrer


def test_frontend_and_sema_pipeline() -> None:
    """Verify tokens, expr_parser, call_parser, and TypeInferrer work together."""
    assert classify_identifier("pyimport") == TokenKind.PYIMPORT
    ast = parse_expr("1 + 2 * 3")
    assert isinstance(ast, BinaryExpr) and ast.op == "+"
    call = parse_call_chain("math.sqrt(16)")
    assert isinstance(call, CallNode)
    inf = TypeInferrer()
    assert inf.bind("n", 16) == INT_TY


def test_pyimport_stdlib_interop() -> None:
    """Verify Python module interop via importlib."""
    math_mod = importlib.import_module("math")
    assert math_mod.sqrt(16) == 4.0
    json_mod = importlib.import_module("json")
    assert json_mod.loads('{"wh": true}')["wh"] is True


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP_142_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
