"""WHISP-281 executable Rust-kernel acceptance tests."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_tensor_kernels_compile_and_pass_rust_reference_tests():
    module = ROOT / "whisper_core" / "src" / "tensor_ops.rs"
    workspace = ROOT / "tests" / "v02" / "_whisp281_tensor"
    workspace.mkdir(parents=True, exist_ok=True)
    binary = workspace / ("tensor_tests.exe" if sys.platform == "win32" else "tensor_tests")
    try:
        compile_result = subprocess.run(
            ["rustc", "--edition=2021", "--test", str(module), "-o", str(binary)],
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        )
        assert compile_result.returncode == 0, compile_result.stderr
        run = subprocess.run([str(binary), "--nocapture"], capture_output=True, text=True, timeout=30)
        assert run.returncode == 0, run.stdout + "\n" + run.stderr
        assert "3 passed" in run.stdout, run.stdout
    finally:
        binary.unlink(missing_ok=True)
        (workspace / "tensor_tests.pdb").unlink(missing_ok=True)
        workspace.rmdir()


def main() -> int:
    rc = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if rc == pytest.ExitCode.OK:
        print("WHISP281_TENSOR_KERNELS_PASS")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
