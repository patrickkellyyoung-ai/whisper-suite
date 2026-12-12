"""Executable test wrapper for ATLAS-192: Native CUDA RoPE PTX kernel."""

import subprocess
import sys


def main() -> int:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core\Cargo.toml",
        "cuda::kernels::rope::tests",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    assert res.returncode == 0, f"cargo test failed with {res.returncode}"
    assert "2 passed; 0 failed" in res.stdout
    print("ATLAS-192 PASS: Native CUDA RoPE PTX kernel tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
