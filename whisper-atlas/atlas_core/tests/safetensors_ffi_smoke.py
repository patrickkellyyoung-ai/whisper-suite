"""Runner entry point for ATLAS-063's real Rust C ABI unit tests."""

from pathlib import Path
import subprocess
import sys


def main() -> int:
    crate = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["cargo", "test", "--manifest-path", str(crate / "Cargo.toml"),
         "safetensors::ffi::tests", "--", "--nocapture"],
        cwd=crate,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    print(result.stdout, end="")
    if result.returncode:
        return result.returncode
    print("ATLAS-063 SAFETENSORS C ABI PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
