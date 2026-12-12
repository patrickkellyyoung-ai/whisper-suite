# ATLAS-113: 64-byte aligned buffer pool tests.
#
# Real assertions live in the Rust unit tests inside
# atlas_core/src/alloc.rs (64-byte alignment at sizes 0..4096, live byte /
# buffer accounting returning to exactly 0 after drop, free-list reuse of
# dropped storage, buffer usability after the pool itself is dropped, and
# content round-trip with an f32 view). This harness runs them through
# cargo --lib and fails loudly on any non-zero exit.
#
# Run: python tests/test_alloc_atlas113.py
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = ROOT / "atlas_core" / "Cargo.toml"
TARGET = ROOT / "atlas_core" / "src" / "alloc.rs"


def main() -> int:
    if not TARGET.is_file() or TARGET.stat().st_size < 3000:
        print(f"FAIL: deliverable missing/too small: {TARGET}")
        return 1
    proc = subprocess.run(
        ["cargo", "test", "--quiet", "--lib", "--manifest-path", str(CARGO_TOML),
         "alloc::tests"],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    tail = (proc.stdout or "") + (proc.stderr or "")
    print(tail[-3000:])
    if proc.returncode != 0:
        print("ATLAS-113 FAIL: cargo test alloc exited non-zero")
        return 1
    if "5 passed" not in tail:
        print("ATLAS-113 FAIL: expected 5 Rust suites to pass")
        return 1
    print("ATLAS-113 PASS: 64-byte aligned pool; live bytes return to 0 after drop; reuse verified (cargo test --lib)")
    print("ATLAS113_ALLOC_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
