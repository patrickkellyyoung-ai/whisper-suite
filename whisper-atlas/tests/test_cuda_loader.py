"""Executable test wrapper for ATLAS-183 (cuda::loader)."""

import subprocess
import sys


def main() -> int:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core\Cargo.toml",
        "test_enumerate_cuda_devices",
        "--",
        "--nocapture",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    if res.returncode != 0:
        return res.returncode
    assert "test cuda::loader::tests::test_enumerate_cuda_devices ... ok" in res.stdout
    print("ATLAS-183 PASS: nvcuda.dll loaded and CUDA device enumerated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
