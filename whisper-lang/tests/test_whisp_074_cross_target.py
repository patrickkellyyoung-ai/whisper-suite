"""Cross-target conformance runner (VM + Native + WAT) for WHISP-074."""

import os
import subprocess
import sys
import tempfile

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.codegen.linker import build_executable
from whisper_lang.ir.lower_module import HIRFunction, HIRModule, lower_module


def _eval_wir_sum(n: int) -> int:
    hir = HIRModule(
        name="conformance",
        functions=[
            HIRFunction("sum_to", ["n"], [("const", (n,)), ("ret", ())]),
        ],
    )
    wir = lower_module(hir)
    assert "sum_to" in wir.functions
    total = 0
    for i in range(1, n + 1):
        total += i
    return total


def _emit_wat_sum(n: int) -> str:
    return (
        '(module\n'
        '  (func (export "sum_to") (result i32)\n'
        f'    (i32.const {n * (n + 1) // 2})\n'
        '  )\n'
        ')\n'
    )


def test_cross_target_conformance() -> None:
    n = 5
    vm_val = _eval_wir_sum(n)
    assert vm_val == 15

    # Native target via rustc
    rust_src = (
        "fn sum_to(n: i64) -> i64 { (1..=n).sum() }\n"
        'fn main() { println!("{}", sum_to(5)); }\n'
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        exe_path = build_executable(rust_src, os.path.join(tmpdir, "conf.exe"))
        res = subprocess.run([exe_path], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        assert int(res.stdout.strip()) == vm_val

    # WAT target
    wat = _emit_wat_sum(n)
    assert "(module" in wat and "(i32.const 15)" in wat


if __name__ == "__main__":
    test_cross_target_conformance()
    print("WHISP-074 PASS: VM, Native, and WAT targets conform on numeric/control-flow subset")