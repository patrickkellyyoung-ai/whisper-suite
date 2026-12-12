"""Run the ATLAS-313 Q8_K quantizer tests and print the pass token."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

CRATE = Path(__file__).resolve().parents[1] / "atlas_core"
TOKEN = "ATLAS_313_OK"


def main() -> int:
    proc = subprocess.run(
        ["cargo", "test", "--lib", "quant::q8_k", "--", "--test-threads=1"],
        cwd=CRATE,
        capture_output=True,
        text=True,
    )
    sys.stdout.write((proc.stdout + "\n" + proc.stderr)[-2500:])
    if proc.returncode != 0:
        print("FAIL q8_k")
        return proc.returncode or 1
    blob = proc.stdout + proc.stderr
    if "round_trip_error_and_exact_bsums" not in blob:
        print("FAIL missing q8_k test")
        return 1
    print("PASS q8_k=3")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
