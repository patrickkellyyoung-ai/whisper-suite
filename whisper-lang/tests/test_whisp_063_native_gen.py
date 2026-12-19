"""WHISP-063: native Rust source generation and real compiler verification."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_gen import NativeCodegenError, NativeRustGenerator  # noqa: E402
from whisper_lang.ir import wir  # noqa: E402


def _fn(name, params, ret_type, instructions, returned):
    function = wir.Function(name, params, ret_type)
    block = function.add_block("entry")
    for instruction in instructions:
        block.add(instruction)
    block.add(wir.Instruction("ret", args=() if returned is None else (returned,)))
    return function


@pytest.fixture
def native_module():
    i64 = wir.IntType(64, True)
    string = wir.StringType()
    point = wir.StructType("Point", (("x", i64), ("label", string)))
    module = wir.Module("native_contract")
    module.add_struct(point)

    add_result = wir.Operand("sum", i64)
    add = _fn("add", [wir.Operand("a", i64), wir.Operand("b", i64)], i64,
              [wir.Instruction("add", add_result,
                               (wir.Operand("a", i64), wir.Operand("b", i64)), ty=i64)],
              add_result)
    module.add_function(add)

    call_result = wir.Operand("answer", i64)
    caller = _fn("call_add", [], i64,
                 [wir.Instruction("call", call_result,
                                  ("@add", wir.Constant(20, i64), wir.Constant(22, i64)), ty=i64)],
                 call_result)
    module.add_function(caller)

    greeting = _fn("greeting", [], string, [], wir.Constant('hello "native"\n', string))
    module.add_function(greeting)

    x_value = wir.Operand("x", i64)
    getter = _fn("point_x", [wir.Operand("point", point)], i64,
                 [wir.Instruction("field_get", x_value,
                                  (wir.Operand("point", point), "x"), ty=i64)], x_value)
    module.add_function(getter)

    made = wir.Operand("point", point)
    maker = _fn("make_point", [wir.Operand("x", i64), wir.Operand("label", string)], point,
                [wir.Instruction("struct_init", made,
                                 (wir.Operand("x", i64), wir.Operand("label", string)),
                                 ty=point, attrs={"fields": ["x", "label"]})], made)
    module.add_function(maker)
    return module


def test_wir_functions_arithmetic_calls_strings_and_structs_are_emitted(native_module):
    source = NativeRustGenerator().generate(native_module)
    assert "pub struct Point" in source
    assert "pub fn add(a: i64, b: i64) -> i64" in source
    assert "a + b" in source
    assert "pub fn call_add() -> i64" in source and "add((20 as i64), (22 as i64))" in source
    assert "pub fn greeting() -> String" in source
    assert '"hello \\\"native\\\"\\n".to_string()' in source
    assert "point.x" in source
    assert "Point { x: x, label: label }" in source


def test_generated_source_compiles_with_rustc(native_module):
    rustc = shutil.which("rustc")
    if not rustc:
        pytest.skip("rustc is unavailable")
    source = NativeRustGenerator().generate(native_module)
    output = ROOT / "target" / "whisp063_contract.rmeta"
    output.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [rustc, "--crate-name", "whisp063_contract", "--crate-type", "lib",
         "--emit", "metadata", "-o", str(output), "-"],
        input=source, text=True, capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert output.is_file() and output.stat().st_size > 0


def test_unsupported_control_flow_fails_explicitly():
    i64 = wir.IntType(64, True)
    fn = wir.Function("branchy", [], i64)
    block = fn.add_block("entry")
    block.add(wir.Instruction("br", args=("next",)))
    fn.add_block("next").add(wir.Instruction("ret", args=(wir.Constant(0, i64),)))
    module = wir.Module("unsupported")
    module.add_function(fn)
    with pytest.raises(NativeCodegenError, match="control-flow"):
        NativeRustGenerator().generate(module)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("WHISP-063_NATIVE_GEN_TESTS_OK")
    raise SystemExit(rc)
