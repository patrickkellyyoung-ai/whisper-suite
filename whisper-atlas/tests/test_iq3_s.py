"""Executable test wrapper for ATLAS-328 (quant::iq3_s)."""

import subprocess
import sys


def main() -> int:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core\Cargo.toml",
        "quant::iq3_s",
        "--",
        "--nocapture",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    if res.returncode != 0:
        return res.returncode
    assert "1 passed; 0 failed" in res.stdout
    print("ATLAS-328 PASS: IQ3_S (110B/256) super-block dequantizer verified within 1e-5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
