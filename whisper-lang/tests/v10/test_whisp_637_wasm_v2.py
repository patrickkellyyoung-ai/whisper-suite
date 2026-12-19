"""WHISP-637 acceptance: WAT -> .wasm binary compiler backend v2."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.wasm_v2 import (  # noqa: E402
    WasmError, assemble, compile_wat, compile_wat_file, parse_wat,
    validate_wasm,
)

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not on PATH")

ADD_WAT = """(module
  (func $add (param $a i32) (param $b i32) (result i32)
    local.get $a
    local.get $b
    i32.add)
  (func $main (result i32)
    i32.const 40
    i32.const 2
    call $add)
  (export "add" (func $add))
  (export "main" (func $main))
)
"""


def _run_node(wasm: bytes, expr: str) -> str:
    target = Path(__import__("tempfile").mkdtemp()) / "m.wasm"
    target.write_bytes(wasm)
    proc = subprocess.run(
        [NODE, "-e",
         f"const fs=require('fs');const b=fs.readFileSync({str(target)!r});"
         f"const m=new WebAssembly.Instance(new WebAssembly.Module(b)).exports;"
         f"console.log({expr});"],
        capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def test_compile_wat_produces_valid_binary() -> None:
    wasm = compile_wat(ADD_WAT)
    assert wasm[:4] == b"\x00asm"
    assert wasm[4:8] == b"\x01\x00\x00\x00"
    report = validate_wasm(wasm)
    assert report["ok"] is True, report["problems"]
    assert 1 in report["sections"]  # type
    assert 3 in report["sections"]  # function
    assert 7 in report["sections"]  # export
    assert 10 in report["sections"]  # code


@needs_node
def test_wasm_runs_in_node() -> None:
    wasm = compile_wat(ADD_WAT)
    assert _run_node(wasm, "m.add(40, 2)") == "42"
    assert _run_node(wasm, "m.main()") == "42"


def test_parse_wat_roundtrip() -> None:
    mod = parse_wat(ADD_WAT)
    assert len(mod.funcs) == 2
    assert mod.funcs[0].name == "$add"
    assert [t for _n, t in mod.funcs[0].params] == [0x7F, 0x7F]
    assert mod.funcs[0].results == [0x7F]
    assert mod.exports == [("add", "$add"), ("main", "$main")]


def test_control_flow_if_else() -> None:
    wat = """(module
  (func $max (param $a i32) (param $b i32) (result i32)
    local.get $a
    local.get $b
    i32.gt_s
    if (result i32)
      local.get $a
    else
      local.get $b
    end)
  (export "max" (func $max))
)
"""
    wasm = compile_wat(wat)
    assert validate_wasm(wasm)["ok"]
    if NODE:
        assert _run_node(wasm, "m.max(3, 9)") == "9"
        assert _run_node(wasm, "m.max(7, 2)") == "7"


def test_loop_and_br() -> None:
    wat = """(module
  (func $count (param $n i32) (result i32)
    (local $acc i32)
    i32.const 0
    local.set $acc
    block
      loop
        local.get $n
        i32.eqz
        br_if 1
        local.get $acc
        local.get $n
        i32.add
        local.set $acc
        local.get $n
        i32.const 1
        i32.sub
        local.set $n
        br 0
      end
    end
    local.get $acc)
  (export "count" (func $count))
)
"""
    wasm = compile_wat(wat)
    assert validate_wasm(wasm)["ok"]
    if NODE:
        assert _run_node(wasm, "m.count(5)") == "15"


def test_float_arithmetic() -> None:
    wat = """(module
  (func $half (param $x f64) (result f64)
    local.get $x
    f64.const 2
    f64.div)
  (export "half" (func $half))
)
"""
    wasm = compile_wat(wat)
    assert validate_wasm(wasm)["ok"]
    if NODE:
        assert _run_node(wasm, "m.half(9)") == "4.5"


def test_unsupported_construct_is_typed_error() -> None:
    with pytest.raises(WasmError):
        compile_wat("(module (func $f (result i32) i32.const 1 memory.size))")
    with pytest.raises(WasmError):
        compile_wat("(module (func $f (param $x v128) i32.const 1))")
    with pytest.raises(WasmError):
        compile_wat_file("/no/such/file.wat")


def test_compile_file_writes_wasm(tmp_path: Path) -> None:
    src = tmp_path / "add.wat"
    src.write_text(ADD_WAT, encoding="utf-8")
    out = compile_wat_file(src)
    assert out == tmp_path / "add.wasm"
    assert out.read_bytes()[:4] == b"\x00asm"


def test_assemble_from_parsed_module() -> None:
    mod = parse_wat(ADD_WAT)
    wasm = assemble(mod)
    assert validate_wasm(wasm)["ok"]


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
    print("WHISP-637 PASS: WAT -> .wasm binary compiler backend v2 verified")
    print("WHISP637_WASM_V2_OK")
