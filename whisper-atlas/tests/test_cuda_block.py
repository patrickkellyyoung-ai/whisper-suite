"""Executable test wrapper for ATLAS-197 (cuda::block)."""

import subprocess
import sys


def main() -> int:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core\Cargo.toml",
        "test_cuda_transformer_block_matches_golden",
        "--",
        "--nocapture",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    if res.returncode != 0:
        return res.returncode
    assert "test cuda::block::tests::test_cuda_transformer_block_matches_golden ... ok" in res.stdout
    print("ATLAS-197 PASS: CUDA Transformer block matches golden reference within 1e-4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
