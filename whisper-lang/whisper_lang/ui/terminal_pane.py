"""WHISP-549: Live terminal / command-output pane (`ui.terminal`)."""

from __future__ import annotations

import html
from typing import List


class TerminalPane:
    """Buffers terminal lines and renders a live command-output HTML pane."""

    def __init__(self, max_lines: int = 500) -> None:
        self.max_lines = max_lines
        self.lines: List[str] = []

    def write(self, text: str) -> None:
        for ln in str(text).splitlines():
            self.lines.append(ln)
        if len(self.lines) > self.max_lines:
            self.lines = self.lines[-self.max_lines :]

    def clear(self) -> None:
        self.lines.clear()

    def render(self, title: str = "Terminal") -> str:
        body = "\n".join(html.escape(ln) for ln in self.lines)
        return (
            '<section class="wh-terminal">'
            f'<header class="wh-terminal-title">{html.escape(title)}</header>'
            f'<pre class="wh-terminal-output">{body}</pre>'
            "</section>"
        )
