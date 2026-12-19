"""Real AST/VM, Node, native and Wasmtime acceptance for opt-in DCE."""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import wasmtime

from whisper_lang.codegen.dce_pass import eliminate_functions, eliminate_source, eliminate_wir
from whisper_lang.codegen.js_compiler import compile_source
from whisper_lang.codegen.native_compiler import compile_whisper_to_rust, build_native_exe
from whisper_lang.codegen.wasm_gen import generate_wasm
from whisper_lang.frontend.parser import parse_program
from whisper_lang.ir.wir import Constant, Function, FuncType, Instruction, IntType, Module, Operand
from whisper_lang.vm.interpreter import WhisperInterpreter

SOURCE = (
    "fn unused() -> Int:\n    return 999\n"
    "fn square(x: Int) -> Int:\n    return x * x\n"
    "fn main() -> Int:\n    return square(6)\n"
)


def test_real_vm_equivalence_and_unchanged_input():
    module = parse_program(SOURCE)
    report = eliminate_functions(module)
    assert report.kept == ("main", "square") and report.removed == ("unused",)
    assert [fn.name for fn in module.functions] == ["unused", "square", "main"]
    assert WhisperInterpreter(module).call("main", []) == 36
    assert WhisperInterpreter(report.module).call("main", []) == 36
    assert eliminate_source(SOURCE) == SOURCE[SOURCE.index("fn square"):]
    assert eliminate_functions(report.module).removed == ()
    assert eliminate_functions(module, exports=("unused",)).removed == ()


def test_recursive_groups_and_library_roots():
    source = (
        "fn a():\n    return b()\n"
        "fn b():\n    return a()\n"
        "fn dead():\n    return 1\n"
        "fn main():\n    return a()\n"
    )
    report = eliminate_functions(parse_program(source))
    assert report.kept == ("a", "b", "main")
    assert report.removed == ("dead",)
    library = parse_program("fn api():\n    return 7\nfn spare():\n    return 0\n")
    assert eliminate_functions(library).removed == ()
    assert eliminate_functions(library, entrypoints=("api",)).removed == ("spare",)
    with pytest.raises(ValueError, match="unknown"):
        eliminate_functions(library, entrypoints=("missing",))


def test_dynamic_function_lookup_is_conservative_and_real(caplog):
    source = 'fn hidden():\n    return 11\nfn main():\n    return eval("hidden()")\n'
    module = parse_program(source)
    report = eliminate_functions(module)
    assert report.removed == () and report.reasons
    assert "retained all" in caplog.text
    assert WhisperInterpreter(report.module).call("main", []) == 11


def test_actual_node_optimized_output_and_top_level_roots(tmp_path):
    source = (
        "fn seed():\n    return 5\nfn dead():\n    return -1\n"
        "fn main():\n    print(warm)\nlet warm = seed()\n"
    )
    original, optimized = compile_source(source), compile_source(source, dce=True)
    assert "function dead(" in original and "function dead(" not in optimized
    assert "function seed(" in optimized
    outputs = []
    for index, js in enumerate((original, optimized)):
        path = tmp_path / f"program{index}.js"
        path.write_text(js, encoding="utf-8")
        result = subprocess.run(["node", str(path)], capture_output=True, text=True, timeout=10)
        assert result.returncode == 0, result.stderr
        outputs.append(result.stdout)
    assert outputs == ["5\n", "5\n"]


def test_actual_native_emission_and_executable(tmp_path):
    source = SOURCE.replace("fn main() -> Int:", "fn main():").replace(
        "return square(6)", "print(square(6))"
    )
    path = tmp_path / "program.wh"
    path.write_text(source, encoding="utf-8")
    original = compile_whisper_to_rust(path)
    optimized = compile_whisper_to_rust(path, dce=True)
    assert "fn unused(" in original and "fn unused(" not in optimized
    executable = build_native_exe(path, tmp_path / "optimized.exe", dce=True)
    result = subprocess.run([str(executable)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "36"


def test_actual_wasm_calls_and_exports():
    ty = IntType()
    module = Module("dce")
    for name, value in (("helper", 7), ("unused", 999)):
        fn = Function(name, ret_type=ty)
        fn.add_block("entry").terminator = Instruction("ret", args=(Constant(value, ty),))
        module.add_function(fn)
    main = Function("main", ret_type=ty)
    result = Operand("result", ty)
    block = main.add_block("entry")
    block.instructions.append(Instruction("call", result=result, args=("@helper",), ty=ty))
    block.terminator = Instruction("ret", args=(result,))
    module.add_function(main)
    report = eliminate_wir(module, entrypoints=("main",))
    assert report.removed == ("unused",)
    assert set(module.functions) == {"main", "helper", "unused"}
    engine = wasmtime.Engine()
    store = wasmtime.Store(engine)
    compiled = wasmtime.Module(engine, generate_wasm(module, entrypoints=("main",)))
    instance = wasmtime.Instance(store, compiled, [])
    assert instance.exports(store)["main"](store) == 7
    assert "unused" not in instance.exports(store)


def test_wir_function_reference_in_terminator_is_a_root_edge():
    module = Module("returned-callback")
    helper = Function("helper", ret_type=IntType())
    helper.add_block("entry").terminator = Instruction("ret", args=(Constant(7, IntType()),))
    callback_type = FuncType((), IntType())
    main = Function("main", ret_type=callback_type)
    main.add_block("entry").terminator = Instruction("ret", args=(Operand("@helper", callback_type),))
    module.add_function(helper)
    module.add_function(main)
    module.add_function(Function("unused", ret_type=IntType()))
    report = eliminate_wir(module, entrypoints=("main",))
    assert report.kept == ("helper", "main")
    assert report.removed == ("unused",)
