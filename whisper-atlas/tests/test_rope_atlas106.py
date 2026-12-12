# ATLAS-106: RoPE CPU kernel tests.
#
# Real assertions live in the Rust unit tests inside
# atlas_core/src/ops/rope.rs (position 0 identity, hardcoded pos-1 trig
# anchors plus f64-reference rotations at positions 1/17/128 with norm
# preservation, theta frequency scaling, batched [seq,heads,dim] layout
# with position offset, odd-dim passthrough, and error returns). This
# harness runs them through cargo and fails loudly on any non-zero exit.
#
# Run: python tests/test_rope_atlas106.py
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = ROOT / "atlas_core" / "Cargo.toml"
TARGET = ROOT / "atlas_core" / "src" / "ops" / "rope.rs"


def main() -> int:
    if not TARGET.is_file() or TARGET.stat().st_size < 3000:
        print(f"FAIL: deliverable missing/too small: {TARGET}")
        return 1
    proc = subprocess.run(
        ["cargo", "test", "--quiet", "--lib", "--manifest-path", str(CARGO_TOML),
         "ops::rope::tests"],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    tail = (proc.stdout or "") + (proc.stderr or "")
    print(tail[-3000:])
    if proc.returncode != 0:
        print("ATLAS-106 FAIL: cargo test ops::rope exited non-zero")
        return 1
    if "5 passed" not in tail:
        print("ATLAS-106 FAIL: expected 5 Rust suites to pass")
        return 1
    print("ATLAS-106 PASS: RoPE matches rotations at positions 0/1/17/128, configurable theta + offset (cargo test)")
    print("ATLAS106_ROPE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
