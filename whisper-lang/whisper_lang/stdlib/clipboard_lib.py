"""WHISP-568: Built-in `std.clipboard` cross-platform read/write clipboard."""

from __future__ import annotations

import subprocess
import sys


class ClipboardBackend:
    """Cross-platform clipboard with in-memory fallback for headless environments."""

    def __init__(self, use_os: bool = False) -> None:
        self.use_os = use_os
        self._buffer = ""

    def write(self, text: str) -> None:
        self._buffer = str(text)
        if not self.use_os:
            return
        if sys.platform == "win32":
            subprocess.run(["clip"], input=self._buffer, text=True, check=True)
        elif sys.platform == "darwin":
            subprocess.run(["pbcopy"], input=self._buffer, text=True, check=True)

    def read(self) -> str:
        if not self.use_os:
            return self._buffer
        if sys.platform == "win32":
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "Get-Clipboard"],
                capture_output=True,
                text=True,
                check=True,
            )
            return proc.stdout.rstrip("\r\n")
        if sys.platform == "darwin":
            proc = subprocess.run(["pbpaste"], capture_output=True, text=True, check=True)
            return proc.stdout
        return self._buffer
