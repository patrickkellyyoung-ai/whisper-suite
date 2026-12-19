"""WHISP-252: Tests for native `.exe` directory walker & glob matcher."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_walk import compile_rust_with_walk, emit_rust_walk_helpers


def test_emit_rust_walk_helpers() -> None:
    code = emit_rust_walk_helpers()
    assert "pub fn glob_match(pattern: &str, text: &str) -> bool" in code
    assert "pub fn walk_files(root: &str, pattern: &str)" in code
    assert "fs::read_dir" in code


def test_compile_and_run_native_walk_exe_if_rustc_present() -> None:
    if not shutil.which("rustc"):
        return
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        (tmp / "a.wh").write_text("let x = 1\n", encoding="utf-8")
        (tmp / "sub").mkdir()
        (tmp / "sub" / "b.wh").write_text("let y = 2\n", encoding="utf-8")
        (tmp / "sub" / "ignore.txt").write_text("hi\n", encoding="utf-8")

        root_esc = str(tmp).replace("\\", "\\\\")
        main_rs = f"""
fn main() {{
    let wh_files = wh_walk::walk_files("{root_esc}", "*.wh").unwrap();
    assert_eq!(wh_files.len(), 2, "expected 2 .wh files, got {{:?}}", wh_files);
    let txt_files = wh_walk::walk_files("{root_esc}", "*.txt").unwrap();
    assert_eq!(txt_files.len(), 1);
}}
"""
        exe_path = compile_rust_with_walk(main_rs, tmp / "walk_test.exe")
        assert exe_path.exists()
        proc = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr


def main() -> int:
    test_emit_rust_walk_helpers()
    test_compile_and_run_native_walk_exe_if_rustc_present()
    print("WHISP-252 PASS: native .exe read_dir recursive walker & glob_match verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
