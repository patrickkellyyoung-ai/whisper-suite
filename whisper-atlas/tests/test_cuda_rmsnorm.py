"""Executable test wrapper for ATLAS-191 (cuda::kernels::rmsnorm)."""

import subprocess
import sys


def main() -> int:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core\Cargo.toml",
        "test_cuda_rmsnorm_matches_cpu",
        "--",
        "--nocapture",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    if res.returncode != 0:
        return res.returncode
    assert "test cuda::kernels::rmsnorm::tests::test_cuda_rmsnorm_matches_cpu ... ok" in res.stdout
    print("ATLAS-191 PASS: CUDA RMSNorm PTX kernel matches CPU within 1e-5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
