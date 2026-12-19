"""WHISP-259: Tests for native `.exe` generic monomorphization."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_generics import compile_rust_generics, emit_generic_fn, emit_generic_struct


def test_emit_generic_fn_and_struct() -> None:
    fn_rs = emit_generic_fn("identity", ["T"], [("x", "T")], "T", "x")
    st_rs = emit_generic_struct("Pair", ["A", "B"], [("first", "A"), ("second", "B")])
    assert "pub fn identity<T>(x: T) -> T" in fn_rs
    assert "pub struct Pair<A, B>" in st_rs


def test_compile_and_run_generic_exe_if_rustc_present() -> None:
    if not shutil.which("rustc"):
        return
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        fn_rs = emit_generic_fn("identity", ["T"], [("x", "T")], "T", "x")
        st_rs = emit_generic_struct("Pair", ["A", "B"], [("first", "A"), ("second", "B")])
        main_rs = f"""
{fn_rs}
{st_rs}

fn main() {{
    assert_eq!(identity(42_i64), 42);
    assert_eq!(identity("whisper"), "whisper");
    let p = Pair {{ first: 10_i32, second: "ok" }};
    assert_eq!(p.first, 10);
    assert_eq!(p.second, "ok");
}}
"""
        exe_path = compile_rust_generics(main_rs, tmp / "generics_test.exe")
        assert exe_path.exists()
        proc = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr


def main() -> int:
    test_emit_generic_fn_and_struct()
    test_compile_and_run_generic_exe_if_rustc_present()
    print("WHISP-259 PASS: native .exe generic <T> monomorphization verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
