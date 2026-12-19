"""Build self-contained floating panels for browser userscripts.

``panel(title, widgets)`` returns an injectable JavaScript expression. Widget
definitions are data (never executable HTML): each item may specify ``type``
(``text``, ``button``, ``input``, ``checkbox``, ``link``, ``html``), ``label``,
``value``, ``placeholder``, ``href``, ``id``, ``checked``, ``action`` and
``class``. The returned handle exposes ``element``, ``close()``, ``setTitle``
and ``setValue(id, value)``.

The module is intentionally dependency-free and can be used by a compiler to
emit userscript code without requiring a browser at build time.
"""
from __future__ import annotations

import sys
# When run as a script, Python places this package directory first on
# sys.path; remove it before importing stdlib modules (it contains collections.py).
if sys.path and sys.path[0].replace("/", "\\").lower().endswith("\\whisper_lang\\stdlib"):
    sys.path.pop(0)
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

# Running this file directly from stdlib would otherwise let this directory's
# ``collections.py`` mask Python's standard-library package during imports.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
_STDLIB_DIR = str(Path(__file__).resolve().parent)
if _STDLIB_DIR in sys.path:
    sys.path.remove(_STDLIB_DIR)

__all__ = ["panel", "emit_panel_js", "main"]

_ALLOWED_TYPES = {"text", "button", "input", "checkbox", "link", "html"}


def _normalise_widgets(widgets: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(widgets, (str, bytes)) or not isinstance(widgets, Sequence):
        raise TypeError("widgets must be a sequence of widget mappings")
    result = []
    seen = set()
    for index, item in enumerate(widgets):
        if not isinstance(item, Mapping):
            raise TypeError(f"widget {index} must be a mapping")
        kind = str(item.get("type", "text")).lower()
        if kind not in _ALLOWED_TYPES:
            raise ValueError(f"unsupported widget type: {kind}")
        widget = {key: item[key] for key in (
            "type", "label", "value", "placeholder", "href", "id",
            "checked", "action", "class") if key in item}
        widget["type"] = kind
        if "id" in widget:
            ident = str(widget["id"])
            if not ident or ident in seen:
                raise ValueError("widget ids must be non-empty and unique")
            seen.add(ident)
            widget["id"] = ident
        if kind == "link" and widget.get("href"):
            if str(widget["href"]).strip().lower().startswith(("javascript:", "data:")):
                raise ValueError("unsafe link scheme")
        if kind == "html" and not isinstance(widget.get("value", ""), str):
            raise TypeError("html widget value must be a string")
        result.append(widget)
    return result


def emit_panel_js(title: str, widgets: Sequence[Mapping[str, Any]], *, panel_id: str = "whisper-userscript-panel") -> str:
    """Return JavaScript that creates a styled, accessible floating panel.

    Widget labels/text use ``textContent``; only an explicitly declared
    ``html`` widget is inserted as HTML, making raw HTML opt-in.
    """
    if not isinstance(title, str):
        raise TypeError("title must be a string")
    if not isinstance(panel_id, str) or not panel_id:
        raise ValueError("panel_id must be a non-empty string")
    payload = json.dumps({"title": title, "widgets": _normalise_widgets(widgets),
                          "panelId": panel_id}, ensure_ascii=True, separators=(",", ":"))
    # Keep the payload safe when embedded in a <script> block.
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    return """(function(config) {
  const existing = document.getElementById(config.panelId);
  if (existing) existing.remove();
  const root = document.createElement('section');
  root.id = config.panelId;
  root.setAttribute('role', 'dialog');
  root.setAttribute('aria-label', config.title);
  root.style.cssText = 'position:fixed;right:16px;top:16px;z-index:2147483647;min-width:240px;max-width:min(420px,calc(100vw - 32px));max-height:calc(100vh - 32px);overflow:auto;background:#202124;color:#f1f3f4;border:1px solid #5f6368;border-radius:10px;box-shadow:0 6px 24px #0008;font:14px/1.45 system-ui,sans-serif;padding:12px';
  const header = document.createElement('header');
  header.style.cssText = 'display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:10px;font-weight:600';
  const heading = document.createElement('span');
  heading.textContent = config.title;
  heading.dataset.panelTitle = 'true';
  const close = document.createElement('button');
  close.type = 'button'; close.textContent = '×'; close.setAttribute('aria-label', 'Close panel');
  close.style.cssText = 'background:transparent;color:inherit;border:0;font-size:20px;cursor:pointer';
  close.addEventListener('click', () => root.remove());
  header.append(heading, close); root.append(header);
  const body = document.createElement('div');
  body.style.cssText = 'display:grid;gap:8px'; root.append(body);
  for (const w of config.widgets) {
    const row = document.createElement('div');
    row.style.cssText = 'display:flex;align-items:center;gap:8px;min-width:0';
    let control;
    if (w.type === 'html') {
      control = document.createElement('div'); control.innerHTML = w.value || '';
    } else if (w.type === 'text') {
      control = document.createElement('span'); control.textContent = w.label ?? w.value ?? '';
    } else if (w.type === 'link') {
      control = document.createElement('a'); control.textContent = w.label ?? w.value ?? w.href ?? '';
      control.href = w.href || '#'; control.target = '_blank'; control.rel = 'noopener noreferrer';
      control.style.color = '#8ab4f8';
    } else if (w.type === 'checkbox') {
      control = document.createElement('input'); control.type = 'checkbox'; control.checked = Boolean(w.checked ?? w.value);
    } else if (w.type === 'button') {
      control = document.createElement('button'); control.type = 'button'; control.textContent = w.label ?? w.value ?? 'Action';
      if (typeof w.action === 'string' && /^[A-Za-z_$][\\w$]*$/.test(w.action) && typeof globalThis[w.action] === 'function')
        control.addEventListener('click', () => globalThis[w.action](control, root));
      control.style.cssText = 'cursor:pointer;padding:5px 10px;border-radius:5px;border:1px solid #777;background:#303134;color:inherit';
    } else {
      control = document.createElement('input'); control.type = 'text'; control.value = w.value ?? '';
      if (w.placeholder) control.placeholder = w.placeholder;
      control.style.cssText = 'min-width:0;flex:1;padding:5px;border-radius:4px;border:1px solid #777;background:#303134;color:inherit';
    }
    if (w.id) control.id = w.id;
    if (w.class) control.className = w.class;
    if (w.type !== 'text' && w.type !== 'html' && w.label && w.type !== 'button') {
      const label = document.createElement('label'); label.textContent = w.label;
      if (w.id) label.htmlFor = w.id;
      row.append(label);
    }
    row.append(control); body.append(row);
  }
  (document.body || document.documentElement).append(root);
  return {
    element: root,
    close: () => root.remove(),
    setTitle: value => { heading.textContent = String(value); root.setAttribute('aria-label', String(value)); },
    setValue: (id, value) => { const el = root.querySelector('#' + CSS.escape(id)); if (!el) return false; if (el.type === 'checkbox') el.checked = Boolean(value); else if ('value' in el) el.value = String(value); else el.textContent = String(value); return true; }
  };
})(""" + payload + ")"


def panel(title: str, widgets: Sequence[Mapping[str, Any]], *, panel_id: str = "whisper-userscript-panel") -> str:
    """Alias matching the userscript API name ``dom.panel(title, widgets)``."""
    return emit_panel_js(title, widgets, panel_id=panel_id)


def main() -> int:
    js = panel("Demo", [{"type": "text", "value": "ready"},
                         {"type": "button", "label": "Run"}])
    if "document.createElement" not in js or "ready" not in js:
        raise RuntimeError("panel generation smoke failed")
    print("WHISP518_DOM_PANEL_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
