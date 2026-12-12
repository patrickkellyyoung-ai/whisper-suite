# ATLAS-116: contiguous KV cache tests.
#
# Real assertions live in the Rust unit tests inside
# atlas_core/src/kv_cache.rs (exact byte accounting, per-layer/head/pos
# reads and contiguous attention views, full-cache rejection + reset/
# truncate, atomic append_all, step-visibility semantics, and the
# acceptance proof: step-by-step incremental decode whose causal
# attention outputs match full-sequence prefill within 1e-4 at every
# position). This harness runs them through cargo --lib and fails loudly
# on any non-zero exit.
#
# Run: python tests/test_kv_cache_atlas116.py
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = ROOT / "atlas_core" / "Cargo.toml"
TARGET = ROOT / "atlas_core" / "src" / "kv_cache.rs"


def main() -> int:
    if not TARGET.is_file() or TARGET.stat().st_size < 4000:
        print(f"FAIL: deliverable missing/too small: {TARGET}")
        return 1
    proc = subprocess.run(
        ["cargo", "test", "--quiet", "--lib", "--manifest-path", str(CARGO_TOML),
         "kv_cache::tests"],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    tail = (proc.stdout or "") + (proc.stderr or "")
    print(tail[-3000:])
    if proc.returncode != 0:
        print("ATLAS-116 FAIL: cargo test kv_cache exited non-zero")
        return 1
    if "6 passed" not in tail:
        print("ATLAS-116 FAIL: expected 6 Rust suites to pass")
        return 1
    print("ATLAS-116 PASS: KV cache append/read/reset with byte accounting; incremental decode matches full prefill attention within 1e-4 (cargo test --lib)")
    print("ATLAS116_KV_CACHE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
