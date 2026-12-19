"""WHISP-282 executable tests for the zero-dependency Rust JSON module."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_json_module_compiles_and_runs_its_real_rust_unit_tests():
    module = ROOT / "whisper_core" / "src" / "json.rs"
    workspace = ROOT / "tests" / "v02" / "_whisp282_json"
    workspace.mkdir(parents=True, exist_ok=True)
    binary = workspace / ("json_tests.exe" if sys.platform == "win32" else "json_tests")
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
        (workspace / "json_tests.pdb").unlink(missing_ok=True)
        workspace.rmdir()


def main() -> int:
    rc = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if rc == pytest.ExitCode.OK:
        print("WHISP282_JSON_RFC8259_PASS")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
