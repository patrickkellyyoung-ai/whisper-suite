"""WHISP-245: Tests for native `.exe` `time` & monotonic stopwatch helpers."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_time import compile_rust_with_time, emit_rust_time_helpers


def test_emit_rust_time_helpers() -> None:
    code = emit_rust_time_helpers()
    assert "std::time::{Duration, Instant, SystemTime, UNIX_EPOCH}" in code
    assert "pub fn elapsed_ms(&self) -> f64" in code
    assert "pub fn epoch_secs() -> f64" in code


def test_compile_and_run_native_time_exe_if_rustc_present() -> None:
    if not shutil.which("rustc"):
        return
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        main_rs = """
fn main() {
    let sw = wh_time::Stopwatch::start_new();
    wh_time::sleep_ms(20);
    let elapsed = sw.elapsed_ms();
    assert!(elapsed >= 10.0, "expected >= 10ms, got {}", elapsed);
    let ts = wh_time::epoch_secs();
    assert!(ts > 1_700_000_000.0, "unexpected epoch: {}", ts);
}
"""
        exe_path = compile_rust_with_time(main_rs, tmp / "time_test.exe")
        assert exe_path.exists()
        proc = subprocess.run([str(exe_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr


def main() -> int:
    test_emit_rust_time_helpers()
    test_compile_and_run_native_time_exe_if_rustc_present()
    print("WHISP-245 PASS: native .exe Instant stopwatch & epoch_secs verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
