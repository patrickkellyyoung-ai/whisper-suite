"""Run the ATLAS-187 CUDA H2D/D2H round trip and print the pass token."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

CRATE = Path(__file__).resolve().parents[1] / "atlas_core"
TOKEN = "ATLAS_187_OK"


def main() -> int:
    proc = subprocess.run(
        ["cargo", "test", "--lib", "cuda::transfer::", "--", "--test-threads=1"],
        cwd=CRATE,
        capture_output=True,
        text=True,
    )
    sys.stdout.write((proc.stdout + "\n" + proc.stderr)[-2500:])
    if proc.returncode != 0:
        print("FAIL cuda transfer")
        return proc.returncode or 1
    blob = proc.stdout + proc.stderr
    if "mmap_slice_roundtrip_matches_bytes" not in blob:
        print("FAIL missing round-trip test")
        return 1
    print("PASS h2d=1")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
