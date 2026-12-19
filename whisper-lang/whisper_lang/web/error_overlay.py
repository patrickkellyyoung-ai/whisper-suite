"""WHISP-497: Error overlay showing friendly `.wh` tracebacks in browser during dev."""

from __future__ import annotations

import html


def render_error_overlay(
    file_name: str,
    line: int,
    code: str,
    message: str,
    snippet: str = "",
) -> str:
    return (
        '<div id="wh-error-overlay" role="alert" '
        'style="position:fixed;inset:0;background:rgba(15,17,26,0.94);color:#f8fafc;'
        'padding:2rem;font-family:ui-monospace,monospace;z-index:99999;">'
        f'<h2 style="color:#ef4444;margin-top:0;">Whisper Error [{html.escape(code)}]</h2>'
        f'<p><strong>{html.escape(file_name)}:{line}</strong> — {html.escape(message)}</p>'
        f'<pre style="background:#1e293b;padding:1rem;border-radius:6px;overflow:auto;">'
        f'{html.escape(snippet)}</pre>'
        "</div>"
    )
