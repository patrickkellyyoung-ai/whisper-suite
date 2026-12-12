"""Executable test wrapper for ATLAS-332 (quant::gemv_iq4_xs)."""

import subprocess
import sys


def main() -> int:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core\Cargo.toml",
        "quant::gemv_iq4_xs",
        "--",
        "--nocapture",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    if res.returncode != 0:
        return res.returncode
    assert "1 passed; 0 failed" in res.stdout
    print("ATLAS-332 PASS: IQ4_XS x Q8_K GEMV matches f32 reference within 1e-3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
