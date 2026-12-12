"""Executable test wrapper for ATLAS-334 (quant::gemv_iq3)."""

import subprocess
import sys


def main() -> int:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core\Cargo.toml",
        "quant::gemv_iq3",
        "--",
        "--nocapture",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    if res.returncode != 0:
        return res.returncode
    assert "1 passed; 0 failed" in res.stdout
    print("ATLAS-334 PASS: IQ3_S and IQ3_XXS GEMV kernels verified within 2e-3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
