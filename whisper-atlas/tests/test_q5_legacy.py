"""Executable test wrapper for ATLAS-307 (quant::q5_legacy)."""

import subprocess
import sys


def main() -> int:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core\Cargo.toml",
        "quant::q5_legacy",
        "--",
        "--nocapture",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    if res.returncode != 0:
        return res.returncode
    assert "2 passed; 0 failed" in res.stdout
    print("ATLAS-307 PASS: Q5_0 and Q5_1 bit-accurate 5-bit unpacking verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
