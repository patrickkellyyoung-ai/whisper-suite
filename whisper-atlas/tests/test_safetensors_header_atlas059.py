# ATLAS-059: safetensors header length & JSON parser tests.
#
# Real assertions live in the Rust unit tests in
# atlas_core/src/safetensors/header.rs: synthetic valid/overlap/
# truncation/dtype cases plus the acceptance-specific golden-fixture
# parse (21 tensors, embed shape/offsets exact), bad_header.safetensors
# rejection, short-prefix safety, and the 100MB header-length cap.
# This harness runs them through cargo --lib and fails loudly on any
# non-zero exit.
#
# Run: python tests/test_safetensors_header_atlas059.py
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = ROOT / "atlas_core" / "Cargo.toml"
TARGET = ROOT / "atlas_core" / "src" / "safetensors" / "header.rs"


def main() -> int:
    if not TARGET.is_file() or TARGET.stat().st_size < 8000:
        print(f"FAIL: deliverable missing/too small: {TARGET}")
        return 1
    proc = subprocess.run(
        ["cargo", "test", "--quiet", "--lib", "--manifest-path", str(CARGO_TOML),
         "safetensors::header::tests"],
        cwd=ROOT, capture_output=True, text=True, timeout=900,
    )
    tail = (proc.stdout or "") + (proc.stderr or "")
    print(tail[-3000:])
    if proc.returncode != 0:
        print("ATLAS-059 FAIL: cargo test safetensors::header exited non-zero")
        return 1
    if "6 passed" not in tail:
        print("ATLAS-059 FAIL: expected 6 Rust header suites to pass")
        return 1
    print("ATLAS-059 PASS: safetensors u64 header (100MB cap) + JSON entries/shapes/dtypes/offsets parse; golden parses, bad_header rejected (cargo test --lib)")
    print("ATLAS059_SAFETENSORS_HEADER_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
