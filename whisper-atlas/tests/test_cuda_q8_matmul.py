"""Executable test wrapper for ATLAS-195 (cuda::kernels::q8_matmul)."""

import subprocess
import sys


def main() -> int:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core\Cargo.toml",
        "test_cuda_q8_matmul_matches_cpu",
        "--",
        "--nocapture",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    if res.returncode != 0:
        return res.returncode
    assert "test cuda::kernels::q8_matmul::tests::test_cuda_q8_matmul_matches_cpu ... ok" in res.stdout
    print("ATLAS-195 PASS: CUDA Q8_0 dequant-matmul matches CPU reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
