"""Run the ATLAS-193 fused SwiGLU kernel and print the pass token."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

CRATE = Path(__file__).resolve().parents[1] / "atlas_core"
TOKEN = "ATLAS_193_OK"


def main() -> int:
    proc = subprocess.run(
        ["cargo", "test", "--lib", "cuda::kernels::swiglu::", "--", "--test-threads=1"],
        cwd=CRATE,
        capture_output=True,
        text=True,
    )
    sys.stdout.write((proc.stdout + "\n" + proc.stderr)[-2500:])
    if proc.returncode != 0:
        print("FAIL swiglu")
        return proc.returncode or 1
    if "matches_cpu_within_1e5" not in (proc.stdout + proc.stderr):
        print("FAIL missing swiglu test")
        return 1
    print("PASS swiglu=1")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
