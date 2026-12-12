"""Executable test wrapper for ATLAS-338 (quant::ffi_iquant)."""

import subprocess
import sys


def main() -> int:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core\Cargo.toml",
        "quant::ffi_iquant",
        "--",
        "--nocapture",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    if res.returncode != 0:
        return res.returncode
    assert "1 passed; 0 failed" in res.stdout
    print("ATLAS-338 PASS: C ABI atlas_dequant_iquant & atlas_gemv_iquant verified for all 6 I-quant types")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
