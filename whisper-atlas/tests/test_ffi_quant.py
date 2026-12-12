"""Executable test wrapper for ATLAS-321 (quant::ffi_quant)."""

import subprocess
import sys


def main() -> int:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core\Cargo.toml",
        "quant::ffi_quant",
        "--",
        "--nocapture",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    if res.returncode != 0:
        return res.returncode
    assert "1 passed; 0 failed" in res.stdout
    print("ATLAS-321 PASS: C ABI atlas_dequant_rows & atlas_quant_gemv verified for Q4_K/Q5_K/Q6_K/Q8_0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
