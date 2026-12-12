# ATLAS-105: RMSNorm & LayerNorm kernel tests.
#
# Real assertions live in the Rust unit tests inside
# atlas_core/src/ops/norm.rs (exact RMSNorm/LayerNorm values vs golden
# references at atol 1e-6, row-wise and in-place agreement, eps damping and
# large-magnitude stability, error returns). This harness runs them through
# cargo and fails loudly on any non-zero exit.
#
# Run: python tests/test_norm_atlas105.py
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = ROOT / "atlas_core" / "Cargo.toml"
TARGET = ROOT / "atlas_core" / "src" / "ops" / "norm.rs"


def main() -> int:
    if not TARGET.is_file() or TARGET.stat().st_size < 3000:
        print(f"FAIL: deliverable missing/too small: {TARGET}")
        return 1
    proc = subprocess.run(
        ["cargo", "test", "--quiet", "--manifest-path", str(CARGO_TOML),
         "ops::norm::tests"],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    tail = (proc.stdout or "") + (proc.stderr or "")
    print(tail[-3000:])
    if proc.returncode != 0:
        print("ATLAS-105 FAIL: cargo test ops::norm exited non-zero")
        return 1
    if "5 passed" not in tail:
        print("ATLAS-105 FAIL: expected 5 Rust suites to pass")
        return 1
    print("ATLAS-105 PASS: RMSNorm + LayerNorm match golden references within atol 1e-6; rows/in-place agree; eps stable (cargo test)")
    print("ATLAS105_NORM_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
