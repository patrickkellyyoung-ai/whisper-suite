"""WHISP-540: input controls (`ui.button`, `ui.text_input`, `ui.textarea`, `ui.toggle`, `ui.dropdown`).

Two faces of the same controls:

* **Python builders** render server-side HTML (fully escaped) for
  templates and the ``whisper serve`` gate pages.
* **JS controls** (:data:`CONTROLS_JS`, exposed as ``WhisperUI``)
  build live DOM nodes on top of the WHISP-528 reactive runtime:
  pass a signal and the control binds two-ways — typing updates the
  signal, signal writes update the control.

Labels/values are always text (never parsed as HTML), mirroring the
reactive runtime's textContent-only rule.
"""
from __future__ import annotations

import html

from whisper_lang.codegen.js_reactive import RUNTIME_MARKER, reactive_runtime_js


class UiError(ValueError):
    pass


def _esc(value) -> str:
    return html.escape(str(value), quote=True)


def _check_id(control_id) -> str:
    cid = str(control_id or "")
    if not cid:
        raise UiError("control id must be a non-empty string")
    return cid


# ---------------------------------------------------------------------------
# Python-side HTML builders
# ---------------------------------------------------------------------------

def button(label, *, control_id: str = "btn", on_click: str | None = None) -> str:
    _check_id(control_id)
    onclick = f' onclick="{_esc(on_click)}"' if on_click else ""
    return (f'<button type="button" class="ui-button" id="{_esc(control_id)}"'
            f"{onclick}>{_esc(label)}</button>")


def text_input(*, control_id: str = "txt", label: str = "", value: str = "",
               placeholder: str = "") -> str:
    _check_id(control_id)
    label_html = f'<label for="{_esc(control_id)}">{_esc(label)}</label>' if label else ""
    return (f'{label_html}<input type="text" class="ui-text-input" '
            f'id="{_esc(control_id)}" name="{_esc(control_id)}" '
            f'value="{_esc(value)}" placeholder="{_esc(placeholder)}">')


def textarea(*, control_id: str = "area", label: str = "", value: str = "",
             placeholder: str = "", rows: int = 4) -> str:
    _check_id(control_id)
    if not isinstance(rows, int) or isinstance(rows, bool) or rows < 1:
        raise UiError(f"rows must be a positive int, got {rows!r}")
    label_html = f'<label for="{_esc(control_id)}">{_esc(label)}</label>' if label else ""
    return (f'{label_html}<textarea class="ui-textarea" id="{_esc(control_id)}" '
            f'name="{_esc(control_id)}" rows="{rows}" '
            f'placeholder="{_esc(placeholder)}">{html.escape(str(value))}</textarea>')


def toggle(*, control_id: str = "tgl", label: str = "", checked: bool = False) -> str:
    _check_id(control_id)
    mark = " checked" if checked else ""
    return (f'<label class="ui-toggle"><input type="checkbox" '
            f'id="{_esc(control_id)}" name="{_esc(control_id)}"{mark}> '
            f"{_esc(label)}</label>")


def _option_value_label(option) -> tuple[str, str]:
    if isinstance(option, dict):
        value = option.get("value", option.get("name", ""))
        label = option.get("label", value)
        return str(value), str(label)
    return str(option), str(option)


def dropdown(options, *, control_id: str = "dd", label: str = "",
             value: str | None = None) -> str:
    _check_id(control_id)
    opts = list(options)
    if not opts:
        raise UiError("dropdown needs at least one option")
    pairs = [_option_value_label(o) for o in opts]
    values = [v for v, _ in pairs]
    if value is not None and str(value) not in values:
        raise UiError(f"dropdown value {value!r} is not one of {values}")
    selected = str(value) if value is not None else values[0]
    option_html = "".join(
        f'<option value="{_esc(v)}"' + (" selected" if v == selected else "")
        + f">{_esc(label_text)}</option>"
        for v, label_text in pairs)
    label_html = f'<label for="{_esc(control_id)}">{_esc(label)}</label>' if label else ""
    return (f'{label_html}<select class="ui-dropdown" id="{_esc(control_id)}" '
            f'name="{_esc(control_id)}">{option_html}</select>')


# ---------------------------------------------------------------------------
# JS controls (WhisperUI) on top of the WHISP-528 reactive runtime
# ---------------------------------------------------------------------------

CONTROLS_MARKER = "__WHISPER_UI_CONTROLS__"

CONTROLS_JS = r"""// __WHISPER_UI_CONTROLS__ — Whisper UI input controls (WHISP-540).
const WhisperUI = {
  button(label, onClick) {
    return h("button", {
      type: "button", className: "ui-button",
      onClick: () => { if (onClick) onClick(); },
    }, String(label));
  },
  text_input(opts = {}) {
    const el = h("input", {
      type: "text", className: "ui-text-input",
      placeholder: opts.placeholder || "",
      "aria-label": opts.label || "",
    });
    if (opts.signal) {
      el.value = opts.signal.get() ?? "";
      on(el, "input", () => opts.signal.set(el.value));
      effect(() => {
        const v = opts.signal.get() ?? "";
        if (el.value !== v) el.value = v;
      });
    } else if (opts.value !== undefined) {
      el.value = opts.value;
    }
    if (opts.onInput) on(el, "input", () => opts.onInput(el.value));
    return el;
  },
  textarea(opts = {}) {
    const el = h("textarea", {
      className: "ui-textarea", rows: String(opts.rows || 4),
      placeholder: opts.placeholder || "",
      "aria-label": opts.label || "",
    });
    if (opts.signal) {
      el.value = opts.signal.get() ?? "";
      on(el, "input", () => opts.signal.set(el.value));
      effect(() => {
        const v = opts.signal.get() ?? "";
        if (el.value !== v) el.value = v;
      });
    } else if (opts.value !== undefined) {
      el.value = opts.value;
    }
    if (opts.onInput) on(el, "input", () => opts.onInput(el.value));
    return el;
  },
  toggle(opts = {}) {
    const box = h("input", { type: "checkbox", className: "ui-toggle-input" });
    if (opts.signal) {
      box.checked = !!opts.signal.get();
      on(box, "change", () => opts.signal.set(box.checked));
      effect(() => { box.checked = !!opts.signal.get(); });
    } else if (opts.checked !== undefined) {
      box.checked = !!opts.checked;
    }
    if (opts.onToggle) on(box, "change", () => opts.onToggle(box.checked));
    const label = h("label", { className: "ui-toggle" }, box, String(opts.label || ""));
    return label;
  },
  dropdown(opts = {}) {
    const options = opts.options || [];
    if (!options.length) throw new Error("ui.dropdown needs at least one option");
    const pairs = options.map((o) =>
      typeof o === "string" ? [o, o] : [String(o.value ?? o.name ?? ""), String(o.label ?? o.value ?? o.name ?? "")]);
    const sel = h("select", { className: "ui-dropdown", "aria-label": opts.label || "" });
    for (const [value, text] of pairs) {
      const opt = h("option", { value });
      opt.textContent = text;
      sel.appendChild(opt);
    }
    if (opts.signal) {
      sel.value = String(opts.signal.get() ?? pairs[0][0]);
      on(sel, "change", () => opts.signal.set(sel.value));
      effect(() => { sel.value = String(opts.signal.get() ?? pairs[0][0]); });
    } else if (opts.value !== undefined) {
      sel.value = String(opts.value);
    }
    if (opts.onSelect) on(sel, "change", () => opts.onSelect(sel.value));
    return sel;
  },
};
"""


def controls_js() -> str:
    """The WhisperUI JavaScript controls source."""
    return CONTROLS_JS


def with_controls(compiled_js: str) -> str:
    """Prepend reactive runtime + WhisperUI controls to compiled JS (once)."""
    if not isinstance(compiled_js, str):
        raise UiError(f"compiled JS must be str, got {type(compiled_js).__name__}")
    if CONTROLS_MARKER in compiled_js:
        return compiled_js
    base = compiled_js if RUNTIME_MARKER in compiled_js else reactive_runtime_js() + "\n"
    return base + CONTROLS_JS + "\n" + compiled_js


__all__ = [
    "UiError", "button", "text_input", "textarea", "toggle", "dropdown",
    "CONTROLS_JS", "CONTROLS_MARKER", "controls_js", "with_controls",
]
