"""Executable test wrapper for ATLAS-312 (quant::q2_k)."""

import subprocess
import sys


def main() -> int:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core\Cargo.toml",
        "quant::q2_k",
        "--",
        "--nocapture",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    if res.returncode != 0:
        return res.returncode
    assert "1 passed; 0 failed" in res.stdout
    print("ATLAS-312 PASS: Q2_K super-block (256) dequantizer matches reference within 1e-5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
