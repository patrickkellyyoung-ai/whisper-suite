"""WHISP-495: Open `whisper serve app.wh --window` in its own frameless desktop window."""

from __future__ import annotations

import shutil
from typing import List, Optional


def find_app_browser() -> Optional[str]:
    for candidate in ("msedge", "chrome", "google-chrome", "chromium"):
        path = shutil.which(candidate)
        if path:
            return path
    return None


def build_window_command(url: str, width: int = 1024, height: int = 720, browser_exe: Optional[str] = None) -> List[str]:
    exe = browser_exe or find_app_browser() or "msedge"
    return [
        exe,
        f"--app={url}",
        f"--window-size={width},{height}",
        "--new-window",
    ]
