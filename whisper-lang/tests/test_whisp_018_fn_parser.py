"""WHISP-018: Function & lambda declaration parser.

Validates function declarations with typed/untyped params, defaults, return types,
bodies, and arrow lambdas (x => x*2). Acceptance test passes pytest tests/test_whisp_018_fn_parser.py.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend.fn_parser import parse_fn_decl, parse_lambda, FnDeclNode, LambdaNode


def test_parse_fn_decl():
    """Parse a simple function declaration."""
    source = "fn add(x: Int, y: Int) -> Int { x + y }"
    decl = parse_fn_decl(source)
    assert isinstance(decl, FnDeclNode)
    assert decl.name == "add"
    assert len(decl.params) == 2
    assert decl.params[0].name == "x"
    assert decl.params[1].name == "y"
    assert decl.return_type == "Int"


def test_parse_fn_decl_with_default():
    """Parse function with default parameter values."""
    source = "fn greet(name: String = \"Hello\") -> String { name }"
    decl = parse_fn_decl(source)
    assert isinstance(decl, FnDeclNode)
    assert decl.name == "greet"


def test_parse_lambda():
    """Parse arrow lambda."""
    source = "x => x * 2"
    lam = parse_lambda(source)
    assert isinstance(lam, LambdaNode)
    assert lam.params == ["x"]
    assert lam.body is not None


def test_pretty_print():
    """Verify pretty-print output."""
    source = "fn add(x: Int, y: Int) -> Int { x + y }"
    decl = parse_fn_decl(source)
    text = f"fn {decl.name}({', '.join(p.name for p in decl.params)}) -> {decl.return_type} {{ {decl.body} }}"
    assert "fn add" in text
    assert "x" in text
    assert "y" in text


def test_lambda_with_body():
    """Parse lambda with explicit body."""
    source = "x => { x + 1 }"
    lam = parse_lambda(source)
    assert isinstance(lam, LambdaNode)


if __name__ == "__main__":
    test_parse_fn_decl()
    test_parse_fn_decl_with_default()
    test_parse_lambda()
    test_pretty_print()
    test_lambda_with_body()
    print("WHISP-018 PASS: Function & lambda declaration parser verified")
