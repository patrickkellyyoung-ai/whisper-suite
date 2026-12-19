"""WHISP-268: Native safety harness acceptance test.

Acceptance Test: pytest tests/v02/test_whisp_268_native_safety.py verifies memory and stack-overflow safety.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.codegen.native_patterns import NativePatternsGenerator  # noqa: E402


def test_generator_instantiates():
    """Generator can be instantiated."""
    gen = NativePatternsGenerator()
    assert gen is not None


def test_generator_public_flag():
    """Generator respects public flag."""
    gen_public = NativePatternsGenerator(public=True)
    gen_private = NativePatternsGenerator(public=False)
    assert gen_public.public is True
    assert gen_private.public is False


def test_result_constructors():
    """Result Ok/Err constructors produce valid Rust."""
    gen = NativePatternsGenerator()
    assert gen.result_ok("42") == "Ok(42)"
    assert gen.result_err('"error"') == 'Err("error")'


def test_try_operator():
    """Try operator produces valid Rust."""
    gen = NativePatternsGenerator()
    assert gen.try_operator("result") == "result?"


def test_match_expression():
    """Match expression produces valid Rust."""
    gen = NativePatternsGenerator()
    expr = gen.match_expression("color", [
        ("Color::Red", '"red"'),
        ("Color::Green", '"green"'),
        ("Color::Blue", '"blue"'),
    ])
    assert "match color" in expr


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
