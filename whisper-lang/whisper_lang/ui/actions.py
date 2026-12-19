"""WHISP-554: clipboard copy button & download trigger helpers (`ui.actions`).

``WhisperUI.copy_button(label, text)`` copies via
``navigator.clipboard.writeText`` with a textarea +
``execCommand("copy")`` fallback for non-secure contexts, flashes a
"Copied!" confirmation on the button, and accepts either a fixed
string or a thunk producing the text at click time.
``WhisperUI.download_button(label, {filename, content|url, mime})``
triggers a browser download through a temporary anchor (Blob URLs
for in-memory content, revoked after the click). The Python side
provides the server-rendered counterparts plus filename
sanitisation and MIME inference for download responses.
"""
from __future__ import annotations

import html
import mimetypes
from pathlib import Path

from whisper_lang.codegen.js_reactive import RUNTIME_MARKER, reactive_runtime_js


class ActionsError(ValueError):
    pass


# ---------------------------------------------------------------------------
# Python helpers
# ---------------------------------------------------------------------------

def sanitize_filename(filename: str) -> str:
    """Reduce a download filename to a safe basename (no traversal)."""
    if not isinstance(filename, str) or not filename.strip():
        raise ActionsError(f"filename must be a non-empty string, got {filename!r}")
    name = Path(filename.replace("\\", "/")).name.strip()
    if not name or name in (".", ".."):
        raise ActionsError(f"unsafe download filename: {filename!r}")
    return name


def infer_mime(filename: str, default: str = "application/octet-stream") -> str:
    mime, _ = mimetypes.guess_type(sanitize_filename(filename))
    return mime or default


def content_disposition(filename: str) -> str:
    return f'attachment; filename="{sanitize_filename(filename)}"'


def download_payload(filename: str, content, mime: str | None = None) -> tuple[bytes, dict]:
    """(bytes, headers) for a download response; str or bytes content."""
    name = sanitize_filename(filename)
    data = content.encode("utf-8") if isinstance(content, str) else bytes(content)
    headers = {
        "Content-Type": mime or infer_mime(name),
        "Content-Disposition": content_disposition(name),
        "Content-Length": str(len(data)),
    }
    return data, headers


def copy_button(label: str = "Copy", text: str = "", *,
                control_id: str = "copy-btn") -> str:
    """Server-rendered copy button; pair with ACTIONS_JS for behaviour."""
    if not control_id:
        raise ActionsError("control id must be non-empty")
    return (f'<button type="button" class="ui-copy-button" '
            f'id="{html.escape(str(control_id), quote=True)}" '
            f'data-copy-text="{html.escape(str(text), quote=True)}">'
            f"{html.escape(str(label))}</button>")


def download_anchor(url: str, filename: str, label: str = "Download") -> str:
    """Server-rendered download anchor (href + download attribute)."""
    name = sanitize_filename(filename)
    return (f'<a class="ui-download-button" href="{html.escape(str(url), quote=True)}" '
            f'download="{html.escape(name, quote=True)}">{html.escape(str(label))}</a>')


# ---------------------------------------------------------------------------
# JS actions (WhisperUI.copy_button / download_button)
# ---------------------------------------------------------------------------

ACTIONS_MARKER = "__WHISPER_UI_ACTIONS__"

ACTIONS_JS = r"""// __WHISPER_UI_ACTIONS__ — Whisper UI clipboard/download actions (WHISP-554).
async function __whisperCopyText(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    await navigator.clipboard.writeText(text);
    return true;
  }
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  let ok = false;
  try { ok = document.execCommand("copy"); } finally { ta.remove(); }
  if (!ok) throw new Error("copy failed: execCommand returned false");
  return true;
}

WhisperUI.copyButton = WhisperUI.copy_button = function (label, textOrGetter, opts = {}) {
  const btn = h("button", { type: "button", className: "ui-copy-button" },
                String(label ?? "Copy"));
  const original = btn.textContent;
  on(btn, "click", async () => {
    const text = typeof textOrGetter === "function" ? textOrGetter() : String(textOrGetter ?? "");
    try {
      await __whisperCopyText(text);
      btn.textContent = opts.copiedLabel || "Copied!";
      setTimeout(() => { btn.textContent = original; }, opts.feedbackMs ?? 1500);
      if (opts.onCopied) opts.onCopied(text);
    } catch (err) {
      btn.textContent = opts.failedLabel || "Copy failed";
      setTimeout(() => { btn.textContent = original; }, opts.feedbackMs ?? 1500);
      if (opts.onError) opts.onError(err);
    }
  });
  return btn;
};

WhisperUI.downloadButton = WhisperUI.download_button = function (label, opts = {}) {
  const btn = h("button", { type: "button", className: "ui-download-button" },
                String(label ?? "Download"));
  on(btn, "click", async () => {
    const filename = String(opts.filename || "download");
    let url = opts.url || null;
    let objectUrl = null;
    try {
      if (!url) {
        const content = typeof opts.content === "function" ? opts.content() : opts.content;
        const mime = opts.mime || "application/octet-stream";
        const blob = content instanceof Blob ? content : new Blob([content ?? ""], { type: mime });
        objectUrl = URL.createObjectURL(blob);
        url = objectUrl;
      }
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      if (opts.onDownload) opts.onDownload(filename);
    } finally {
      if (objectUrl) setTimeout(() => URL.revokeObjectURL(objectUrl), 0);
    }
  });
  return btn;
};
"""


def actions_js() -> str:
    return ACTIONS_JS


def with_actions(compiled_js: str) -> str:
    """Prepend reactive runtime + controls + actions JS (once)."""
    if not isinstance(compiled_js, str):
        raise ActionsError(f"compiled JS must be str, got {type(compiled_js).__name__}")
    if ACTIONS_MARKER in compiled_js:
        return compiled_js
    from whisper_lang.ui.controls import CONTROLS_MARKER, controls_js
    base = compiled_js if RUNTIME_MARKER in compiled_js \
        else reactive_runtime_js() + "\n"
    if CONTROLS_MARKER not in base:
        base += controls_js() + "\n"
    return base + ACTIONS_JS + "\n" + compiled_js


__all__ = [
    "ActionsError", "sanitize_filename", "infer_mime", "content_disposition",
    "download_payload", "copy_button", "download_anchor",
    "ACTIONS_JS", "ACTIONS_MARKER", "actions_js", "with_actions",
]
