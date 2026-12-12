# ATLAS-112: quantized MatMul dispatch router tests.
#
# Real assertions live in the Rust unit tests inside
# atlas_core/src/ops/dispatch.rs (F32/F16/Q8_0/Q4_0 routes against the FP32
# kernel over hand-built weight encodings, explicit UnsupportedDtype
# rejection for ids 3/7/24/30/999 with no silent casting, and shape/
# truncation errors). This harness runs them through cargo --lib and fails
# loudly on any non-zero exit.
#
# Run: python tests/test_dispatch_atlas112.py
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = ROOT / "atlas_core" / "Cargo.toml"
TARGET = ROOT / "atlas_core" / "src" / "ops" / "dispatch.rs"


def main() -> int:
    if not TARGET.is_file() or TARGET.stat().st_size < 3000:
        print(f"FAIL: deliverable missing/too small: {TARGET}")
        return 1
    proc = subprocess.run(
        ["cargo", "test", "--quiet", "--lib", "--manifest-path", str(CARGO_TOML),
         "ops::dispatch::tests"],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    tail = (proc.stdout or "") + (proc.stderr or "")
    print(tail[-3000:])
    if proc.returncode != 0:
        print("ATLAS-112 FAIL: cargo test ops::dispatch exited non-zero")
        return 1
    if "4 passed" not in tail:
        print("ATLAS-112 FAIL: expected 4 Rust suites to pass")
        return 1
    print("ATLAS-112 PASS: F32/F16/Q8_0/Q4_0 matmul routes correct; unsupported dtypes fail explicitly, no silent cast (cargo test --lib)")
    print("ATLAS112_DISPATCH_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
