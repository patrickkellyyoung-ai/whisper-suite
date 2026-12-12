# ATLAS-109: bounds-checked embedding lookup tests.
#
# Real assertions live in the Rust unit tests inside
# atlas_core/src/ops/embed.rs (F32/F16/Q8_0 row decoding incl. known half
# bit patterns and Q8 block scales, batch lookup, structured errors for
# out-of-range tokens/truncation/bad shapes, and the golden
# single_safetensors embed_tokens table). This harness runs them through
# cargo --lib and fails loudly on any non-zero exit.
#
# Run: python tests/test_embed_atlas109.py
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = ROOT / "atlas_core" / "Cargo.toml"
TARGET = ROOT / "atlas_core" / "src" / "ops" / "embed.rs"


def main() -> int:
    if not TARGET.is_file() or TARGET.stat().st_size < 3000:
        print(f"FAIL: deliverable missing/too small: {TARGET}")
        return 1
    proc = subprocess.run(
        ["cargo", "test", "--quiet", "--lib", "--manifest-path", str(CARGO_TOML),
         "ops::embed::tests"],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    tail = (proc.stdout or "") + (proc.stderr or "")
    print(tail[-3000:])
    if proc.returncode != 0:
        print("ATLAS-109 FAIL: cargo test ops::embed exited non-zero")
        return 1
    if "5 passed" not in tail:
        print("ATLAS-109 FAIL: expected 5 Rust suites to pass")
        return 1
    print("ATLAS-109 PASS: F32/F16/Q8 embedding lookup from mapped weights; OOB token structured error; golden embed_tokens row exact (cargo test --lib)")
    print("ATLAS109_EMBED_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
