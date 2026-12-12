"""Run the ATLAS-037 read-only mmap cargo tests and print the pass token."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "atlas_core"
TOKEN = "ATLAS_037_OK"


def main() -> int:
    proc = subprocess.run(
        ["cargo", "test", "--lib", "mmap_file::", "--", "--test-threads=1"],
        cwd=CRATE,
        capture_output=True,
        text=True,
    )
    tail = (proc.stdout + "\n" + proc.stderr)[-2000:]
    sys.stdout.write(tail)
    if proc.returncode != 0:
        print("FAIL cargo mmap")
        return proc.returncode or 1
    if "maps_golden_gguf_readonly" not in (proc.stdout + proc.stderr):
        print("FAIL missing golden map test")
        return 1
    print("PASS mmap=2")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
