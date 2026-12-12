"""Runner entry point for ATLAS-060's real Rust unit tests."""

from pathlib import Path
import subprocess
import sys


def main() -> int:
    crate = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["cargo", "test", "--manifest-path", str(crate / "Cargo.toml"),
         "safetensors::header::tests", "--", "--nocapture"],
        cwd=crate,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    print(result.stdout, end="")
    if result.returncode:
        return result.returncode
    print("ATLAS-060 SAFETENSORS HEADER PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
