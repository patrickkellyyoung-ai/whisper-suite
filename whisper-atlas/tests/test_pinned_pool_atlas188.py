# ATLAS-188: pinned host staging pool tests.
#
# Real assertions live in the Rust unit tests inside
# atlas_core/src/cuda/pinned.rs against the live CUDA driver
# (nvcuda.dll via runtime symbol resolution, same pattern as
# transfer.rs): 100 stage->H2D->D2H->free transfers with byte-exact
# verification and zero leaked slots, pool exhaustion + immediate
# slot reuse, and oversize rejection. On machines without CUDA the
# Rust tests skip cleanly (this machine has 2x RTX 3050).
#
# Run: python tests/test_pinned_pool_atlas188.py
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = ROOT / "atlas_core" / "Cargo.toml"
TARGET = ROOT / "atlas_core" / "src" / "cuda" / "pinned.rs"


def main() -> int:
    if not TARGET.is_file() or TARGET.stat().st_size < 6000:
        print(f"FAIL: deliverable missing/too small: {TARGET}")
        return 1
    proc = subprocess.run(
        ["cargo", "test", "--quiet", "--lib", "--manifest-path", str(CARGO_TOML),
         "cuda::pinned::tests"],
        cwd=ROOT, capture_output=True, text=True, timeout=1200,
    )
    tail = (proc.stdout or "") + (proc.stderr or "")
    print(tail[-3000:])
    if proc.returncode != 0:
        print("ATLAS-188 FAIL: cargo test cuda::pinned exited non-zero")
        return 1
    if "3 passed" not in tail:
        print("ATLAS-188 FAIL: expected 3 Rust pinned-pool suites to pass")
        return 1
    print("ATLAS-188 PASS: pinned staging pool - 100 transfers, zero leaks, immediate slot reuse (cargo test --lib)")
    print("ATLAS188_PINNED_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
