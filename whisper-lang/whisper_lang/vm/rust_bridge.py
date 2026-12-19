"""WHISP-291: Python <-> `whisper_core` auto-accelerator bridge."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional


def find_whisper_core_cli(root: Optional[Path] = None) -> Optional[Path]:
    base = root or Path(__file__).resolve().parent.parent.parent
    candidates = [
        base / "target" / "release" / "whisper_core_cli.exe",
        base / "target" / "debug" / "whisper_core_cli.exe",
        base / "whisper_core" / "target" / "release" / "whisper_core_cli.exe",
        base / "whisper_core" / "target" / "debug" / "whisper_core_cli.exe",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    found = shutil.which("whisper_core_cli")
    return Path(found) if found else None


def run_fast(wh_file: Path, cli_path: Optional[Path] = None) -> str:
    exe = cli_path or find_whisper_core_cli()
    if exe is None:
        raise FileNotFoundError("whisper_core_cli binary not found")
    proc = subprocess.run([str(exe), "run", str(wh_file)], capture_output=True, text=True, check=True)
    return proc.stdout.strip()
