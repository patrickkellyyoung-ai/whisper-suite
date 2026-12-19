# WHISP-068: Rust bytecode VM tests.
#
# Acceptance: cargo test vm executes arithmetic, loops, and function
# calls in whisper_core. Real assertions live in the Rust unit tests
# in whisper_core/src/vm.rs; this harness runs them via cargo and
# fails loudly on any non-zero exit or missing suite.
#
# Run: python tests/test_whisp_068_vm.py
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = ROOT / "whisper_core" / "Cargo.toml"
TARGET = ROOT / "whisper_core" / "src" / "vm.rs"


def main() -> int:
    if not TARGET.is_file() or TARGET.stat().st_size < 8000:
        print(f"FAIL: deliverable missing/too small: {TARGET}")
        return 1
    proc = subprocess.run(
        ["cargo", "test", "--quiet", "--lib", "--manifest-path", str(CARGO_TOML), "vm::"],
        cwd=ROOT, capture_output=True, text=True, timeout=1200,
    )
    tail = (proc.stdout or "") + (proc.stderr or "")
    print(tail[-3000:])
    if proc.returncode != 0:
        print("WHISP-068 FAIL: cargo test vm exited non-zero")
        return 1
    passed = sum(int(m) for m in re.findall(r"(\d+) passed", tail))
    failed = sum(int(m) for m in re.findall(r"(\d+) failed", tail))
    if passed < 7 or failed:
        print(f"WHISP-068 FAIL: expected >=7 VM suites to pass with 0 failures, "
              f"got passed={passed} failed={failed}")
        return 1
    print("WHISP-068 PASS: register VM executes arithmetic, loops, recursive calls, typed errors (cargo test vm)")
    print("WHISP068_VM_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
