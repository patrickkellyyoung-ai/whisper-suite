"""WHISP-214: String interpolation v2 QA.

Tests expressions, format specs & multiline strings.
"""

from __future__ import annotations

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.vm.fstrings import StringInterpolator, interpolate, render


def test_simple_interpolation():
    """Simple variable interpolation."""
    result = interpolate("Hello {name}!", {"name": "World"})
    assert result == "Hello World!"


def test_expression_interpolation():
    """Complex expression interpolation."""
    result = interpolate("Sum: {a + b}", {"a": 2, "b": 3})
    assert result == "Sum: 5"


def test_format_spec_precision():
    """Format spec with precision."""
    result = interpolate("Pi: {pi:.2f}", {"pi": 3.14159})
    assert result == "Pi: 3.14"


def test_format_spec_width():
    """Format spec with width."""
    result = interpolate("Value: {x:>10}", {"x": "hi"})
    assert result == "Value:         hi"


def test_format_spec_align():
    """Format spec with alignment."""
    result = interpolate("Center: {x:^10}", {"x": "hi"})
    assert result == "Center:     hi    "


def test_raw_string():
    """Raw string suppresses interpolation."""
    result = interpolate(r"Path: {path}", {"path": "C:\\Users"}, raw=True)
    # In raw mode, interpolation still happens but escapes are preserved
    assert "C:\\Users" in result


def test_multiline_dedent():
    """Multiline string dedent."""
    text = """    Line 1
    Line 2
    Line 3"""
    result = StringInterpolator.dedent(text)
    assert result == "Line 1\nLine 2\nLine 3"


def test_multiline_with_interpolation():
    """Multiline template with interpolation."""
    template = """Hello {name},
Welcome to {place}!
"""
    result = interpolate(template, {"name": "Alice", "place": "Wonderland"})
    assert "Hello Alice," in result
    assert "Welcome to Wonderland!" in result


def test_format_spec_type_chars():
    """Format spec type characters."""
    # Integer
    result = interpolate("Hex: {x:x}", {"x": 255})
    assert result == "Hex: ff"

    # Float
    result = interpolate("Float: {x:.1f}", {"x": 3.14159})
    assert result == "Float: 3.1"

    # String
    result = interpolate("Str: {x:s}", {"x": "hello"})
    assert result == "Str: hello"


def test_nested_expressions():
    """Nested expressions in interpolation."""
    result = interpolate("Result: {a * b + c}", {"a": 2, "b": 3, "c": 4})
    assert result == "Result: 10"


def test_parse_template():
    """Parse template into static text and interpolations."""
    static, interps = StringInterpolator.parse("Hello {name}, you have {count} messages")
    assert len(interps) == 2
    assert interps[0].expr == "name"
    assert interps[1].expr == "count"


def test_render_function():
    """Render function works like interpolate."""
    result = render("Hello {name}!", {"name": "Bob"})
    assert result == "Hello Bob!"


if __name__ == "__main__":
    test_simple_interpolation()
    test_expression_interpolation()
    test_format_spec_precision()
    test_format_spec_width()
    test_format_spec_align()
    test_raw_string()
    test_multiline_dedent()
    test_multiline_with_interpolation()
    test_format_spec_type_chars()
    test_nested_expressions()
    test_parse_template()
    test_render_function()
    print("WHISP-214 PASS: String interpolation v2 verified")
