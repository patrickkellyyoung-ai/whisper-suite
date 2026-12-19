"""Tests for WHISP-065 (whisper_lang/codegen/linker.py)."""

import os
import subprocess
import sys
import tempfile

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.codegen.linker import build_executable


def test_build_and_run_standalone_exe() -> None:
    rust_src = 'fn main() { println!("WHISP_EXE_OK: {}", 6 * 7); }\n'
    with tempfile.TemporaryDirectory() as tmpdir:
        exe_path = os.path.join(tmpdir, "hello_whisp.exe")
        built = build_executable(rust_src, exe_path, release=False)
        assert os.path.isfile(built)

        res = subprocess.run([built], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        assert "WHISP_EXE_OK: 42" in res.stdout


if __name__ == "__main__":
    test_build_and_run_standalone_exe()
    print("WHISP-065 PASS: linker.py compiled and executed standalone .exe")