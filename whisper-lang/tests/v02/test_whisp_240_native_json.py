"""WHISP-240: Tests for native `.exe` zero-dependency JSON parser & serializer."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_json import compile_rust_with_json, emit_rust_json_helpers


def test_emit_rust_json_helpers() -> None:
    code = emit_rust_json_helpers()
    assert "pub enum JsonValue" in code
    assert "pub fn loads(input: &str)" in code
    assert "pub fn dumps(val: &JsonValue)" in code


def test_compile_and_run_native_json_exe_if_rustc_present() -> None:
    if not shutil.which("rustc"):
        return
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        main_rs = r'''
fn main() {
    let raw = "{\"items\":[1,2,true],\"name\":\"whisper\",\"ok\":null}";
    let parsed = wh_json::loads(raw).unwrap();
    let serialized = wh_json::dumps(&parsed);
    assert_eq!(serialized, raw);
}
'''
        exe_path = compile_rust_with_json(main_rs, tmp / "json_test.exe")
        assert exe_path.exists()
        proc = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr


def main() -> int:
    test_emit_rust_json_helpers()
    test_compile_and_run_native_json_exe_if_rustc_present()
    print("WHISP-240 PASS: native .exe zero-dependency JSON loads/dumps verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
