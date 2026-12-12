"""Executable test wrapper for ATLAS-208 (cuda::p2p_bridge)."""

import subprocess
import sys


def main() -> int:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas_core\Cargo.toml",
        "test_cross_device_activation_transfer_parity",
        "--",
        "--nocapture",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    if res.returncode != 0:
        return res.returncode
    assert "test cuda::p2p_bridge::tests::test_cross_device_activation_transfer_parity ... ok" in res.stdout
    print("ATLAS-208 PASS: Cross-device activation transfer matches single-device within 1e-4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
