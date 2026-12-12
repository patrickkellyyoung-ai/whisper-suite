# ATLAS-040: GGUF metadata KV decoder tests.
#
# The real assertions live in the Rust unit tests inside
# atlas_core/src/gguf/metadata.rs (all 13 value types, nested arrays in
# GGUF v2+v3, malformed-input rejection, and the golden fixture's exact KV
# pairs). This harness runs them through cargo and fails loudly on any
# non-zero exit.
#
# Run: python tests/test_gguf_metadata_atlas040.py
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARGO_TOML = ROOT / "atlas_core" / "Cargo.toml"
TARGET = ROOT / "atlas_core" / "src" / "gguf" / "metadata.rs"


def main() -> int:
    if not TARGET.is_file() or TARGET.stat().st_size < 4000:
        print(f"FAIL: deliverable missing/too small: {TARGET}")
        return 1
    proc = subprocess.run(
        ["cargo", "test", "--quiet", "--manifest-path", str(CARGO_TOML),
         "gguf::metadata::tests"],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    tail = (proc.stdout or "") + (proc.stderr or "")
    print(tail[-3000:])
    if proc.returncode != 0:
        print("ATLAS-040 FAIL: cargo test gguf::metadata exited non-zero")
        return 1
    # The 4 Rust suites must actually have run (guards against a filter that
    # silently matches nothing).
    for suite in ("decodes_all_13_scalar_and_string_types",
                  "decodes_nested_arrays_v2_and_v3",
                  "malformed_inputs_error_instead_of_panicking",
                  "golden_fixture_metadata_matches_exactly"):
        if suite not in tail and "4 passed" not in tail:
            print(f"ATLAS-040 FAIL: Rust suite {suite} did not report")
            return 1
    print("ATLAS-040 PASS: GGUF metadata decoder handles all 13 types, nested arrays, malformed inputs, and golden fixture KVs exactly (cargo test)")
    print("ATLAS040_GGUF_METADATA_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
