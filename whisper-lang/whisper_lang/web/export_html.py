"""WHISP-494: Export any `whisper serve` app as a self-contained static HTML snapshot."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict


def export_static_html(
    title: str,
    body_html: str,
    state: Dict[str, Any] | None = None,
    css: str = "body{font-family:system-ui,sans-serif;margin:2rem;}",
) -> str:
    state_json = json.dumps(state or {})
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="UTF-8" />\n'
        f"  <title>{html.escape(title)}</title>\n"
        f"  <style>{css}</style>\n"
        "</head>\n"
        "<body>\n"
        f"{body_html}\n"
        f"  <script>window.__WHISPER_STATE__ = {state_json};</script>\n"
        "</body>\n"
        "</html>\n"
    )


def write_static_snapshot(
    out_path: str | Path,
    title: str,
    body_html: str,
    state: Dict[str, Any] | None = None,
) -> Path:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(export_static_html(title, body_html, state=state), encoding="utf-8")
    return dest
