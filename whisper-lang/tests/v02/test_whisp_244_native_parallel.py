"""WHISP-244: compile a real chunked parallel loop to a native executable."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.native_compiler import build_native_exe, compile_whisper_to_rust
from whisper_lang.codegen.native_parallel import NativeParallelError, parallel_loop_header


PROGRAM = '''fun main():
    let sum = std::sync::atomic::AtomicI64::new(0)
    parallel for i in 0..2000:
        if i < 2000:
            sum.fetch_add(i, std::sync::atomic::Ordering::Relaxed)
    print(sum.load(std::sync::atomic::Ordering::Relaxed))
'''


def test_parallel_header_rejects_invalid_configuration():
    assert any("AtomicUsize" in line for line in parallel_loop_header("idx", "0", "count"))
    assert any("std::thread::scope" in line for line in parallel_loop_header("idx", "0", "count"))
    try:
        parallel_loop_header("not-valid", "0", "10")
    except NativeParallelError as exc:
        assert "variable" in str(exc)
    else:
        raise AssertionError("invalid variable names must be rejected")
    try:
        parallel_loop_header("idx", "0", "10", chunk_size=0)
    except NativeParallelError as exc:
        assert "chunk_size" in str(exc)
    else:
        raise AssertionError("zero-sized chunks must be rejected")


def test_compiled_executable_runs_chunked_parallel_range():
    build_dir = ROOT / "target" / "whisp244_parallel_acceptance"
    build_dir.mkdir(parents=True, exist_ok=True)
    source = build_dir / "parallel_sum.wh"
    executable = build_dir / "parallel_sum.exe"
    source.write_text(PROGRAM, encoding="utf-8")

    rust = compile_whisper_to_rust(source)
    assert "std::thread::scope" in rust
    assert "AtomicUsize::new(0)" in rust
    built = build_native_exe(source, executable)
    run = subprocess.run([str(built)], cwd=build_dir, capture_output=True, text=True, timeout=30, check=False)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "1999000"


def main() -> int:
    import pytest
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-244 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
