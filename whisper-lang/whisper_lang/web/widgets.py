"""Interactive widgets (button, input, slider, select, checkbox) for Whisper web apps."""
from __future__ import annotations

import html
from typing import Any


def button(label: str, widget_id: str = "btn", on_click: str = "") -> str:
    """Render an interactive Whisper web button."""
    esc_label = html.escape(label)
    esc_id = html.escape(widget_id, quote=True)
    esc_cb = html.escape(on_click, quote=True)
    return f'<button id="{esc_id}" data-wh-widget="button" data-wh-action="{esc_cb}">{esc_label}</button>'


def text_input(label: str, value: str = "", widget_id: str = "input", placeholder: str = "") -> str:
    """Render an interactive text input widget."""
    esc_label = html.escape(label)
    esc_val = html.escape(value, quote=True)
    esc_id = html.escape(widget_id, quote=True)
    esc_ph = html.escape(placeholder, quote=True)
    return (
        f'<label for="{esc_id}">{esc_label}</label>'
        f'<input id="{esc_id}" type="text" value="{esc_val}" placeholder="{esc_ph}" data-wh-widget="input" />'
    )


def slider(label: str, min_val: float = 0.0, max_val: float = 100.0, value: float = 50.0, step: float = 1.0, widget_id: str = "slider") -> str:
    """Render an interactive range slider widget."""
    esc_label = html.escape(label)
    esc_id = html.escape(widget_id, quote=True)
    return (
        f'<label for="{esc_id}">{esc_label}</label>'
        f'<input id="{esc_id}" type="range" min="{min_val}" max="{max_val}" value="{value}" step="{step}" data-wh-widget="slider" />'
    )


def select(label: str, options: list[str], selected: str = "", widget_id: str = "select") -> str:
    """Render an interactive select dropdown widget."""
    esc_label = html.escape(label)
    esc_id = html.escape(widget_id, quote=True)
    opts_html = []
    for opt in options:
        esc_opt = html.escape(opt, quote=True)
        sel_attr = " selected" if opt == selected else ""
        opts_html.append(f'<option value="{esc_opt}"{sel_attr}>{html.escape(opt)}</option>')
    return f'<label for="{esc_id}">{esc_label}</label><select id="{esc_id}" data-wh-widget="select">{"".join(opts_html)}</select>'


def checkbox(label: str, checked: bool = False, widget_id: str = "checkbox") -> str:
    """Render an interactive checkbox widget."""
    esc_label = html.escape(label)
    esc_id = html.escape(widget_id, quote=True)
    chk_attr = " checked" if checked else ""
    return f'<label for="{esc_id}"><input id="{esc_id}" type="checkbox"{chk_attr} data-wh-widget="checkbox" /> {esc_label}</label>'


def main() -> int:
    b = button("Run", widget_id="run_btn", on_click="run_cb")
    i = text_input("Name", value="Ada", widget_id="name_in")
    s = slider("Temp", min_val=0, max_val=1, value=0.7, step=0.1, widget_id="temp_sl")
    sel = select("Model", ["tiny", "small"], selected="small", widget_id="model_sel")
    cb = checkbox("Stream", checked=True, widget_id="stream_cb")

    assert 'data-wh-widget="button"' in b and ">Run</button>" in b
    assert 'data-wh-widget="input"' in i and 'value="Ada"' in i
    assert 'data-wh-widget="slider"' in s and 'type="range"' in s
    assert 'data-wh-widget="select"' in sel and '<option value="small" selected>' in sel
    assert 'data-wh-widget="checkbox"' in cb and " checked" in cb
    print("WHISP_473_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
