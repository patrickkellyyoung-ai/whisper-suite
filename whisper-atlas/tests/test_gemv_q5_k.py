"""Executable test wrapper for ATLAS-315 (quant::gemv_q5_k)."""

import subprocess
import sys


def main() -> int:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core\Cargo.toml",
        "quant::gemv_q5_k",
        "--",
        "--nocapture",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    if res.returncode != 0:
        return res.returncode
    assert "1 passed; 0 failed" in res.stdout
    print("ATLAS-315 PASS: Q5_K x Q8_K GEMV matches f32 reference within 1e-3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
