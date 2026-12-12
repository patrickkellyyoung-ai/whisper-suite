# ATLAS-102: cache-blocked FP32 matmul C = A @ B^T tests.
#
# Real assertions live in the Rust unit tests inside
# atlas_core/src/ops/matmul.rs (exact integer case, f64-reference comparison
# across block sizes 1/3/32/64/10000 on a ragged 65x33x17 problem, a larger
# 130x65x49 tiled problem, degenerate shapes, and error cases). This harness
# runs them through cargo and fails loudly on any non-zero exit.
#
# Run: python tests/test_matmul_atlas102.py
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = ROOT / "atlas_core" / "Cargo.toml"
TARGET = ROOT / "atlas_core" / "src" / "ops" / "matmul.rs"


def main() -> int:
    if not TARGET.is_file() or TARGET.stat().st_size < 3000:
        print(f"FAIL: deliverable missing/too small: {TARGET}")
        return 1
    proc = subprocess.run(
        ["cargo", "test", "--quiet", "--manifest-path", str(CARGO_TOML),
         "ops::matmul::tests"],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    tail = (proc.stdout or "") + (proc.stderr or "")
    print(tail[-3000:])
    if proc.returncode != 0:
        print("ATLAS-102 FAIL: cargo test ops::matmul exited non-zero")
        return 1
    if "4 passed" not in tail:
        print("ATLAS-102 FAIL: expected 4 Rust suites to pass")
        return 1
    print("ATLAS-102 PASS: cache-blocked F32 C=A@B^T matches f64 reference (atol 1e-5 exact-integer gate), block-size invariant (cargo test)")
    print("ATLAS102_MATMUL_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
