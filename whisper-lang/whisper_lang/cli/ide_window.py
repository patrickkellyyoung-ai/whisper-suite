"""WHISP-615: Whisper IDE v2 standalone desktop window (`whisper ide --window`)."""

from __future__ import annotations

from typing import List

from whisper_lang.web.desktop_launch import build_window_command


def build_ide_window_cmd(port: int = 9258, width: int = 1280, height: int = 860) -> List[str]:
    url = f"http://127.0.0.1:{port}/ide/index.html"
    return build_window_command(url, width=width, height=height)
