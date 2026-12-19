"""WHISP-507 acceptance: JS codegen for structs, enums, Ok/Err, match, pipes & ??."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.js_features import (  # noqa: E402
    JsFeatureError, compile_features_file, compile_features_source,
)

DEMO = """struct Point:
    x: Int
    y: Int
enum Color:
    Red
    Green
    Blue
fn classify(v):
    return match v
        Ok(x) => x
        Err(e) => e
fn main():
    let p = Point(1, 2)
    let r = Ok(41) |> classify
    let maybe = none ?? 7
    print(p.x + p.y)
    print(r)
    print(maybe)
main()
"""


def test_struct_emits_class() -> None:
    js = compile_features_source("struct Point:\n    x: Int\n    y: Int\n")
    assert "class Point {" in js
    assert "constructor(x, y) {" in js
    assert "this.x = x;" in js
    assert "this.y = y;" in js


def test_enum_emits_frozen_variant_factories() -> None:
    js = compile_features_source("enum Color:\n    Red\n    Green\n    Blue\n")
    assert "const Color = Object.freeze({" in js
    assert 'Red: () => ({ tag: "Red" })' in js
    assert 'Green: () => ({ tag: "Green" })' in js
    assert 'Blue: () => ({ tag: "Blue" })' in js


def test_enum_with_payload_variants() -> None:
    js = compile_features_source(
        "enum Shape:\n    Circle(r: Float)\n    Rect(w: Float, h: Float)\n")
    assert "Circle: (v0) => ({ tag: \"Circle\", value: [v0] })" in js
    assert "Rect: (v0, v1) => ({ tag: \"Rect\", value: [v0, v1] })" in js


def test_ok_err_constructors() -> None:
    js = compile_features_source("let a = Ok(5)\nlet b = Err(\"boom\")\n")
    assert "const a = {ok: true, value: (5)};" in js
    assert 'const b = {ok: false, error: ("boom")};' in js


def test_match_ok_err_arms() -> None:
    src = (
        "fn classify(v):\n"
        "    return match v\n"
        "        Ok(x) => x\n"
        "        Err(e) => e\n"
    )
    js = compile_features_source(src)
    assert "subject && subject.ok === true" in js
    assert "subject && subject.ok === false" in js
    assert "const x = subject; return x;" in js
    assert "const e = subject; return e;" in js


def test_match_literal_and_wildcard() -> None:
    src = (
        "fn f(v):\n"
        "    return match v\n"
        "        1 => \"one\"\n"
        "        _ => \"other\"\n"
    )
    js = compile_features_source(src)
    assert "subject === 1" in js
    assert "return \"one\";" in js
    assert "return \"other\";" in js


def test_pipe_operator() -> None:
    src = (
        "fn inc(v):\n"
        "    return v + 1\n"
        "fn main():\n"
        "    let r = 41 |> inc\n"
        "    return r\n"
    )
    js = compile_features_source(src)
    assert "inc(41)" in js


def test_null_coalescing() -> None:
    js = compile_features_source("let maybe = none ?? 7\n")
    assert "(null ?? 7)" in js


def test_full_demo_compiles() -> None:
    js = compile_features_source(DEMO, source_name="demo.wh")
    assert "class Point {" in js
    assert "const Color = Object.freeze({" in js
    assert "function classify(v) {" in js
    assert "function main() {" in js
    assert "classify({ok: true, value: (41)})" in js
    assert "(null ?? 7)" in js
    assert "console.log((p.x + p.y))" in js


def test_unsupported_construct_is_typed_error() -> None:
    # pipe |> target must be a plain name or call
    with pytest.raises(JsFeatureError):
        compile_features_source("let x = 1 |> (a + b)\n")
    # bad match arm
    with pytest.raises(JsFeatureError):
        compile_features_source("fn f(v):\n    return match v\n        ???\n")
    with pytest.raises(JsFeatureError):
        compile_features_file("/no/such/file.wh")


def test_compile_file_writes_js(tmp_path: Path) -> None:
    src = tmp_path / "app.wh"
    src.write_text("struct P:\n    a: Int\n", encoding="utf-8")
    out = compile_features_file(src)
    assert out == tmp_path / "app.js"
    assert "class P {" in out.read_text(encoding="utf-8")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    for t in tests:
        try:
            t(tmp)
        except TypeError:
            t()
        print(f"  ok {t.__name__}")
    print("WHISP-507 PASS: JS codegen for structs, enums, Ok/Err, match, pipes & ??")
    print("WHISP507_JS_FEATURES_OK")
