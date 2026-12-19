"""WHISP-381: JS-to-Whisper translation helper QA.

Tests the `whisper translate <file.js>` helper that translates
a supported subset of JavaScript to Whisper (.wh).
"""

from __future__ import annotations

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.tools.js_to_wh import translate_source


def test_translate_simple_function() -> None:
    js = """function greet(name) {
    print('Hello ' + name);
    return 42;
}"""
    wh = translate_source(js)
    assert "fn greet(name):" in wh
    assert "print('Hello ' + name);" in wh
    assert "return 42;" in wh


def test_translate_let_var() -> None:
    js = """function main() {
    let x = 1;
    var y = 2;
    return x + y;
}"""
    wh = translate_source(js)
    assert "let x = 1;" in wh
    assert "let y = 2;" in wh
    assert "return (x + y);" in wh


def test_translate_if_else() -> None:
    js = """function main() {
    if (x > 0) {
        return 1;
    } else {
        return 2;
    }
}"""
    wh = translate_source(js)
    assert "if (x > 0):" in wh
    assert "return 1;" in wh
    assert "else:" in wh
    assert "return 2;" in wh


def test_translate_while_loop() -> None:
    js = """function main() {
    while (x < 10) {
        x = x + 1;
    }
    return x;
}"""
    wh = translate_source(js)
    assert "while (x < 10):" in wh
    assert "x = (x + 1);" in wh
    assert "return x;" in wh


def test_translate_arithmetic() -> None:
    js = """function main() {
    return 2 + 3 * 4;
}"""
    wh = translate_source(js)
    assert "return (2 + (3 * 4));" in wh


def test_translate_comparison() -> None:
    js = """function main() {
    return a == b and c != d;
}"""
    wh = translate_source(js)
    assert "return ((a == b) and (c != d));" in wh


def test_translate_unary() -> None:
    js = """function main() {
    return -5;
}"""
    wh = translate_source(js)
    assert "return (-5);" in wh


def test_translate_function_call() -> None:
    js = """function main() {
    return foo(1, 2);
}"""
    wh = translate_source(js)
    assert "return foo(1, 2);" in wh


def test_translate_assignment() -> None:
    js = """function main() {
    let x = 1;
    x = x + 1;
    return x;
}"""
    wh = translate_source(js)
    assert "let x = 1;" in wh
    assert "x = (x + 1);" in wh
    assert "return x;" in wh


def test_translate_multiple_functions() -> None:
    js = """function a() { return 1; }
function b() { return 2; }"""
    wh = translate_source(js)
    assert "fn a():" in wh
    assert "fn b():" in wh


if __name__ == "__main__":
    test_translate_simple_function()
    test_translate_let_var()
    test_translate_if_else()
    test_translate_while_loop()
    test_translate_arithmetic()
    test_translate_comparison()
    test_translate_unary()
    test_translate_function_call()
    test_translate_assignment()
    test_translate_multiple_functions()
    print("WHISP-381 PASS: JS-to-Whisper translation verified (10 tests)")