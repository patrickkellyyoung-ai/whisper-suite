"""Compile and run the Rust VM module tests without depending on unrelated modules."""
from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "target" / "whisp273_exec_vm_tests"


def run_rust_tests() -> str:
    BUILD.mkdir(parents=True, exist_ok=True)
    harness = BUILD / "harness.rs"
    executable = BUILD / "exec_vm_tests.exe"
    harness.write_text(
        '#[path = "../../src/compiler.rs"]\n'
        "mod compiler;\n"
        '#[path = "../../src/exec_vm.rs"]\n'
        "mod exec_vm;\n"
        '#[path = "../../src/upvalues.rs"]\n'
        "mod upvalues;\n",
        encoding="utf-8",
    )
    compile_result = subprocess.run(
        ["rustc", "--edition=2021", "--test", str(harness), "-o", str(executable)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if compile_result.returncode:
        raise AssertionError(f"rustc test build failed:\n{compile_result.stdout}\n{compile_result.stderr}")
    test_result = subprocess.run(
        [str(executable), "--nocapture"],
        cwd=BUILD,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if test_result.returncode:
        raise AssertionError(f"Rust VM tests failed:\n{test_result.stdout}\n{test_result.stderr}")
    if "test result: ok." not in test_result.stdout or "0 failed" not in test_result.stdout:
        raise AssertionError(f"Rust test output did not report a clean suite:\n{test_result.stdout}")
    return test_result.stdout.rstrip() + "\nWHISP-273 PASS"


def test_native_exec_vm_runs_factorial_fibonacci_loops_closures_and_natives():
    evidence = run_rust_tests()
    print(evidence)
    assert evidence.endswith("WHISP-273 PASS")


def main() -> int:
    import pytest
    result = pytest.main([__file__, "-q", "-s"])
    if result == 0:
        print("WHISP-273 PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
