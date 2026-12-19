"""Tests for WHISP-021 (whisper_lang/frontend/match_parser.py)."""

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.frontend.match_parser import (
    BindingPattern,
    LiteralPattern,
    VariantPattern,
    WildcardPattern,
    parse_enum,
    parse_match,
)


def test_enum_and_nested_match_patterns() -> None:
    enum_src = (
        "enum Result:\n"
        "    Ok(val)\n"
        "    Err(code, msg)\n"
    )
    decl = parse_enum(enum_src)
    assert decl.name == "Result"
    assert len(decl.variants) == 2
    assert decl.variants[1].fields == ["code", "msg"]

    match_src = (
        "match res:\n"
        "    Ok(0) => 'zero'\n"
        "    Ok(x) if x > 10 => 'big'\n"
        "    Err(code, _) => code\n"
        "    _ => 'other'\n"
    )
    expr = parse_match(match_src)
    assert expr.subject == "res"
    assert len(expr.arms) == 4
    assert isinstance(expr.arms[0].pattern, VariantPattern)
    assert isinstance(expr.arms[0].pattern.args[0], LiteralPattern)
    assert expr.arms[1].guard == "x > 10"
    assert isinstance(expr.arms[2].pattern, VariantPattern)
    assert isinstance(expr.arms[2].pattern.args[0], BindingPattern)
    assert isinstance(expr.arms[2].pattern.args[1], WildcardPattern)
    assert isinstance(expr.arms[3].pattern, WildcardPattern)


if __name__ == "__main__":
    test_enum_and_nested_match_patterns()
    print("WHISP-021 PASS: enum variants and nested match patterns with guards verified")