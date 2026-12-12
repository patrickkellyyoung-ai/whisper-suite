# ATLAS-104: elementwise ops + SwiGLU tests.
#
# Real assertions live in the Rust unit tests inside
# atlas_core/src/ops/elementwise.rs (Add/Mul/Scale exactness, SiLU and exact
# erf GELU vs PyTorch reference values at atol 1e-6, saturation safety at
# extreme inputs, SwiGLU values, length-mismatch errors). This harness runs
# them through cargo and fails loudly on any non-zero exit.
#
# Run: python tests/test_elementwise_atlas104.py
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = ROOT / "atlas_core" / "Cargo.toml"
TARGET = ROOT / "atlas_core" / "src" / "ops" / "elementwise.rs"


def main() -> int:
    if not TARGET.is_file() or TARGET.stat().st_size < 3000:
        print(f"FAIL: deliverable missing/too small: {TARGET}")
        return 1
    proc = subprocess.run(
        ["cargo", "test", "--quiet", "--manifest-path", str(CARGO_TOML),
         "ops::elementwise::tests"],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    tail = (proc.stdout or "") + (proc.stderr or "")
    print(tail[-3000:])
    if proc.returncode != 0:
        print("ATLAS-104 FAIL: cargo test ops::elementwise exited non-zero")
        return 1
    if "4 passed" not in tail:
        print("ATLAS-104 FAIL: expected 4 Rust suites to pass")
        return 1
    print("ATLAS-104 PASS: Add/Mul/Scale exact; SiLU + exact erf GELU + SwiGLU match PyTorch references within atol 1e-6 (cargo test)")
    print("ATLAS104_ELEMENTWISE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
