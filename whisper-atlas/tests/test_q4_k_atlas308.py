"""Executable test wrapper for ATLAS-308: Rust Q4_K super-block dequantizer."""

import subprocess
import sys


def main() -> int:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core\Cargo.toml",
        "quant::q4_k::tests",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    assert res.returncode == 0, f"cargo test failed with {res.returncode}"
    assert "1 passed; 0 failed" in res.stdout
    print("ATLAS-308 PASS: Rust Q4_K super-block dequantizer tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
