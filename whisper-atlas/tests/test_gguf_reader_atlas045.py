# ATLAS-045: GGUF metadata-only open mode tests.
#
# Real assertions live in the Rust unit tests added to
# atlas_core/src/gguf/reader.rs (golden fixture opens metadata-only,
# header-only prefix file with ZERO tensor bytes opens identically,
# median open time < 2ms over 31 runs on both golden fixtures, corrupt/
# truncated/missing rejection, synthetic v2+v3 headers). This harness
# runs them through cargo --lib and fails loudly on any non-zero exit.
#
# Run: python tests/test_gguf_reader_atlas045.py
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = ROOT / "atlas_core" / "Cargo.toml"
TARGET = ROOT / "atlas_core" / "src" / "gguf" / "reader.rs"


def main() -> int:
    if not TARGET.is_file() or TARGET.stat().st_size < 20000:
        print(f"FAIL: deliverable missing/too small: {TARGET}")
        return 1
    proc = subprocess.run(
        ["cargo", "test", "--quiet", "--lib", "--manifest-path", str(CARGO_TOML),
         "gguf::reader::tests::metadata_only"],
        cwd=ROOT, capture_output=True, text=True, timeout=900,
    )
    tail = (proc.stdout or "") + (proc.stderr or "")
    print(tail[-4000:])
    if proc.returncode != 0:
        print("ATLAS-045 FAIL: cargo test gguf::reader metadata_only exited non-zero")
        return 1
    if "4 passed" not in tail:
        print("ATLAS-045 FAIL: expected 4 metadata_only Rust suites to pass")
        return 1
    print("ATLAS-045 PASS: metadata-only open parses header+KVs+tensor table without tensor data pages; median <2ms on golden fixtures (cargo test --lib)")
    print("ATLAS045_GGUF_READER_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
