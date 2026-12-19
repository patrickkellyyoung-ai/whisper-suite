"""Run the WHISP-284 .whc serializer tests and print the pass token."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

CRATE = Path(__file__).resolve().parents[1] / "whisper_core"
TOKEN = "WHISP_284_OK"


def main() -> int:
    out = CRATE / "target" / "bytecode_io_test.exe"
    out.parent.mkdir(parents=True, exist_ok=True)
    compiled = subprocess.run(
        ["rustc", "--test", "--edition", "2021", "src/bytecode_io.rs", "-o", str(out)],
        cwd=CRATE,
        capture_output=True,
        text=True,
    )
    if compiled.returncode != 0:
        sys.stdout.write((compiled.stdout + compiled.stderr)[-2000:])
        print("FAIL rustc")
        return compiled.returncode or 1
    proc = subprocess.run([str(out), "--test-threads=1"], cwd=CRATE, capture_output=True, text=True)
    sys.stdout.write((proc.stdout + "\n" + proc.stderr)[-2500:])
    if proc.returncode != 0:
        print("FAIL bytecode_io")
        return proc.returncode or 1
    if "round_trip_whc" not in (proc.stdout + proc.stderr):
        print("FAIL missing round trip")
        return 1
    print("PASS whc=2")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
