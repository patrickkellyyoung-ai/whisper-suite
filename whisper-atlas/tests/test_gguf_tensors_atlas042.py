# ATLAS-042: GGUF alignment & tensor byte-range validator tests.
#
# Real assertions live in the Rust unit tests inside
# atlas_core/src/gguf/tensors.rs (align_up edges, dtype/block byte widths,
# OOB/overlap/misaligned/overflow rejection, and golden-fixture range
# validation with a deliberately corrupted offset). This harness runs them
# through cargo and fails loudly on any non-zero exit.
#
# Run: python tests/test_gguf_tensors_atlas042.py
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = ROOT / "atlas_core" / "Cargo.toml"
TARGET = ROOT / "atlas_core" / "src" / "gguf" / "tensors.rs"


def main() -> int:
    if not TARGET.is_file() or TARGET.stat().st_size < 4000:
        print(f"FAIL: deliverable missing/too small: {TARGET}")
        return 1
    proc = subprocess.run(
        ["cargo", "test", "--quiet", "--manifest-path", str(CARGO_TOML),
         "gguf::tensors::tests"],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    tail = (proc.stdout or "") + (proc.stderr or "")
    print(tail[-3000:])
    if proc.returncode != 0:
        print("ATLAS-042 FAIL: cargo test gguf::tensors exited non-zero")
        return 1
    if "4 passed" not in tail:
        print("ATLAS-042 FAIL: expected 4 Rust suites to pass")
        return 1
    print("ATLAS-042 PASS: aligned data_start computed; golden ranges validate; OOB/overlap/misaligned/overflow rejected (cargo test)")
    print("ATLAS042_GGUF_TENSORS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
