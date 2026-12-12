"""Runner entry point for ATLAS-052's real Rust integration tests."""

from pathlib import Path
import subprocess
import sys


def main() -> int:
    crate = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["cargo", "test", "--manifest-path", str(crate / "Cargo.toml"),
         "--test", "gguf_corrupt", "--", "--nocapture"],
        cwd=crate,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    print(result.stdout, end="")
    if result.returncode:
        return result.returncode
    print("ATLAS-052 CORRUPT FIXTURES PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
