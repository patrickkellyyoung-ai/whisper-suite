"""WHISP-484: Progress bar, spinner & live log stream widget (`web.progress`, `web.log_box`)."""

from __future__ import annotations

import html
from typing import Sequence


def render_progress(value: float, max_value: float = 100.0, label: str = "") -> str:
    pct = max(0.0, min(100.0, (value / max_value) * 100.0 if max_value > 0 else 0.0))
    lbl = f"<label>{html.escape(label)} ({pct:.0f}%)</label>" if label else ""
    return (
        f'<div class="wh-progress">{lbl}'
        f'<progress value="{pct:.2f}" max="100"></progress></div>'
    )


def render_spinner(label: str = "Loading...", active: bool = True) -> str:
    cls = "wh-spinner active" if active else "wh-spinner"
    return f'<div class="{cls}" role="status"><span>{html.escape(label)}</span></div>'


def render_log_box(lines: Sequence[str], max_lines: int = 200) -> str:
    tail = list(lines)[-max_lines:]
    escaped = "\n".join(html.escape(str(ln)) for ln in tail)
    return f'<pre class="wh-log-box">{escaped}</pre>'
