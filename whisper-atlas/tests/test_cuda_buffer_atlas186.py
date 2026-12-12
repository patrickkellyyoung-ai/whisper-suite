"""Executable test wrapper for ATLAS-186: CUDA device buffer allocator & VRAM ledger."""

import subprocess
import sys


def main() -> int:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core\Cargo.toml",
        "cuda::buffer::tests",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    assert res.returncode == 0, f"cargo test failed with {res.returncode}"
    assert "2 passed; 0 failed" in res.stdout
    print("ATLAS-186 PASS: CUDA buffer allocator & VRAM ledger tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
