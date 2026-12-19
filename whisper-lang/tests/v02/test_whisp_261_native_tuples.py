"""WHISP-261: Tests for native `.exe` `tuple` & destructuring codegen."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_tuples import (
    compile_rust_tuples,
    emit_tuple_destructure,
    emit_tuple_expr,
)


def test_emit_tuple_and_destructure() -> None:
    assert emit_tuple_expr(["1", "2"]) == "(1, 2)"
    assert emit_tuple_expr(["42"]) == "(42,)"
    assert emit_tuple_destructure(["a", "b"], "pair()") == "let (a, b) = pair();"
    assert emit_tuple_destructure(["x", "y"], "(1, 2)", mutable=True) == "let (mut x, mut y) = (1, 2);"


def test_compile_and_run_tuple_exe_if_rustc_present() -> None:
    if not shutil.which("rustc"):
        return
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        tup = emit_tuple_expr(["10_i32", "\"whisper\""])
        bind = emit_tuple_destructure(["num", "label"], "make_pair()")
        main_rs = f"""
fn make_pair() -> (i32, &'static str) {{
    {tup}
}}

fn main() {{
    {bind}
    assert_eq!(num, 10);
    assert_eq!(label, "whisper");
}}
"""
        exe_path = compile_rust_tuples(main_rs, tmp / "tuples_test.exe")
        assert exe_path.exists()
        proc = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr


def main() -> int:
    test_emit_tuple_and_destructure()
    test_compile_and_run_tuple_exe_if_rustc_present()
    print("WHISP-261 PASS: native .exe tuple & destructuring codegen verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
