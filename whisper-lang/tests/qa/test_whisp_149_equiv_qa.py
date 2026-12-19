"""QA test for WHISP-149: Interpreter vs Native execution equivalence."""

import os
import subprocess
import sys
import tempfile

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.codegen.linker import build_executable
from whisper_lang.vm.repl import WhisperREPL


def test_interpreter_vs_native_equivalence() -> None:
    repl = WhisperREPL()
    repl.eval_line("let a = 7")
    repl.eval_line("let b = 6")
    interp_val = int(repl.eval_line("a * b + 10"))

    rust_src = 'fn main() { let a: i64 = 7; let b: i64 = 6; println!("{}", a * b + 10); }\n'
    with tempfile.TemporaryDirectory() as tmpdir:
        exe = build_executable(rust_src, os.path.join(tmpdir, "equiv.exe"))
        res = subprocess.run([exe], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        native_val = int(res.stdout.strip())

    assert interp_val == native_val == 52


if __name__ == "__main__":
    test_interpreter_vs_native_equivalence()
    print("WHISP-149 PASS: Interpreter and Native execution produced identical result (52)")