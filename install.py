"""One-command installer for Whisper AI Suite (Whisper ATLAS + Whisper APEX)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    for pkg in ("whisper-atlas", "whisper-apex"):
        target = ROOT / pkg
        print(f"Installing {pkg} from {target}...")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-e", str(target)])
        if r.returncode != 0:
            return r.returncode
    print("\nWhisper AI Suite installed! Run launch_whisper_suite.bat (Windows) or ./launch_whisper_suite.sh (Linux/macOS).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
