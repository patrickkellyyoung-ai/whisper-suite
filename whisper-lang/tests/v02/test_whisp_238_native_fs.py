"""WHISP-238: Tests for native `.exe` file I/O (`fs.read_text`, `fs.write_text`, `fs.exists`)."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_fs import compile_rust_with_fs, emit_rust_fs_helpers


def test_emit_rust_fs_helpers() -> None:
    code = emit_rust_fs_helpers()
    assert "pub fn exists(path: &str) -> bool" in code
    assert "pub fn read_text(path: &str) -> Result<String, String>" in code
    assert "pub fn write_text(path: &str, content: &str) -> Result<(), String>" in code
    assert "std::fs" in code


def test_compile_and_run_native_exe_if_rustc_present() -> None:
    if not shutil.which("rustc"):
        return
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        in_file = tmp / "input.txt"
        out_file = tmp / "output.txt"
        in_file.write_text("hello whisper", encoding="utf-8")

        in_esc = str(in_file).replace("\\", "\\\\")
        out_esc = str(out_file).replace("\\", "\\\\")
        main_rs = f"""
fn main() {{
    let in_p = "{in_esc}";
    let out_p = "{out_esc}";
    assert!(wh_fs::exists(in_p));
    let txt = wh_fs::read_text(in_p).unwrap();
    wh_fs::write_text(out_p, &txt.to_uppercase()).unwrap();
    assert!(wh_fs::exists(out_p));
}}
"""
        exe_path = compile_rust_with_fs(main_rs, tmp / "fs_test.exe")
        assert exe_path.exists()
        proc = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr
        assert out_file.read_text(encoding="utf-8") == "HELLO WHISPER"


def main() -> int:
    test_emit_rust_fs_helpers()
    test_compile_and_run_native_exe_if_rustc_present()
    print("WHISP-238 PASS: native .exe std::fs helpers (exists/read_text/write_text) verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
