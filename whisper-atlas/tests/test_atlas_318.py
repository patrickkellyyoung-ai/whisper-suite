"""Run the ATLAS-318 AVX2 Q4_K and Q6_K dot tests and print the pass token."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

CRATE = Path(__file__).resolve().parents[1] / "atlas_core"
TOKEN = "ATLAS_318_OK"


def main() -> int:
    proc = subprocess.run(
        ["cargo", "test", "--lib", "quant::simd_kquants", "--", "--test-threads=1"],
        cwd=CRATE,
        capture_output=True,
        text=True,
    )
    sys.stdout.write((proc.stdout + "\n" + proc.stderr)[-2500:])
    if proc.returncode != 0:
        print("FAIL simd_kquants")
        return proc.returncode or 1
    if "q4_and_q6_avx2_match_scalar_fallback" not in (proc.stdout + proc.stderr):
        print("FAIL missing simd test")
        return 1
    print("PASS simd=2")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
