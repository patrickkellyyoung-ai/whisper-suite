"""WHISP-257: Tests for native `.exe` subprocess runner (`process.run`)."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_process import compile_rust_with_process, emit_rust_process_helpers


def test_emit_rust_process_helpers() -> None:
    code = emit_rust_process_helpers()
    assert "std::process::Command" in code
    assert "pub fn run(program: &str, args: &[&str]) -> Result<RunOutput, String>" in code


def test_compile_and_run_native_process_exe_if_rustc_present() -> None:
    if not shutil.which("rustc"):
        return
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        main_rs = """
fn main() {
    let res = wh_process::run("cmd", &["/C", "echo", "whisper_proc_ok"]).unwrap();
    assert_eq!(res.status, 0);
    assert!(res.stdout.contains("whisper_proc_ok"), "stdout={:?}", res.stdout);
}
"""
        exe_path = compile_rust_with_process(main_rs, tmp / "proc_test.exe")
        assert exe_path.exists()
        proc = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr


def main() -> int:
    test_emit_rust_process_helpers()
    test_compile_and_run_native_process_exe_if_rustc_present()
    print("WHISP-257 PASS: native .exe std::process::Command runner verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
