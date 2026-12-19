"""Idempotent stylesheet injection for Whisper DOMs and real browser scripts."""

from __future__ import annotations

import sys

if __name__ == "__main__" and sys.path:
    sys.path.pop(0)

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json

from whisper_lang.stdlib.dom_lib import Document, Element

__all__ = ["inject_css", "remove_css", "emit_inject_css_js", "emit_remove_css_js"]


def _validate(style_id: str, css: str = "", nonce: str | None = None) -> None:
    if not isinstance(style_id, str) or not style_id or "\0" in style_id:
        raise ValueError("style_id must be a non-empty string without NUL characters")
    if not isinstance(css, str):
        raise TypeError("css must be a string")
    if nonce is not None and not isinstance(nonce, str):
        raise TypeError("nonce must be a string or None")


def inject_css(document: Document, css: str, style_id: str = "whisper-style", *,
               nonce: str | None = None) -> Element:
    """Create or replace one style node, without interpreting CSS as HTML."""
    _validate(style_id, css, nonce)
    if not isinstance(document, Document):
        raise TypeError("document must be a Whisper DOM Document")
    node = document.get_element_by_id(style_id)
    if node is not None and node.tag != "style":
        raise ValueError(f"style id belongs to a non-style element: {style_id!r}")
    if node is None:
        node = document.create_element("style", {"id": style_id})
        parent = document.select_one("head") or document.select_one("html") or document.root
        parent.append_child(node)
    if nonce is not None:
        node.set_attribute("nonce", nonce)
    node.text_content = css
    return node


def remove_css(document: Document, style_id: str = "whisper-style") -> bool:
    """Remove only the named style node; absence is an ordinary false result."""
    _validate(style_id)
    if not isinstance(document, Document):
        raise TypeError("document must be a Whisper DOM Document")
    node = document.get_element_by_id(style_id)
    if node is None:
        return False
    if node.tag != "style":
        raise ValueError(f"style id belongs to a non-style element: {style_id!r}")
    return node.remove()


def emit_inject_css_js(css: str, style_id: str = "whisper-style", *,
                       nonce: str | None = None) -> str:
    """Return a browser expression that applies CSS and returns its style node."""
    _validate(style_id, css, nonce)
    return (
        "(() => {\n"
        f"  const id = {json.dumps(style_id)};\n"
        "  let node = document.getElementById(id);\n"
        "  if (node && node.tagName !== 'STYLE') {\n"
        "    throw new Error('Style id belongs to a non-style element: ' + id);\n"
        "  }\n"
        "  if (!node) {\n"
        "    node = document.createElement('style');\n"
        "    node.id = id;\n"
        "    const parent = document.head || document.documentElement;\n"
        "    if (!parent) throw new Error('Document has no stylesheet host');\n"
        "    parent.appendChild(node);\n"
        "  }\n"
        + (f"  node.nonce = {json.dumps(nonce)};\n" if nonce is not None else "")
        + f"  node.textContent = {json.dumps(css)};\n"
        "  return node;\n"
        "})()"
    )


def emit_remove_css_js(style_id: str = "whisper-style") -> str:
    _validate(style_id)
    return (
        "(() => {\n"
        f"  const node = document.getElementById({json.dumps(style_id)});\n"
        "  if (!node) return false;\n"
        "  if (node.tagName !== 'STYLE') throw new Error('Style id belongs to a non-style element');\n"
        "  node.remove();\n"
        "  return true;\n"
        "})()"
    )


def main() -> int:
    import pytest
    result = pytest.main([str(ROOT / "tests" / "v04" / "test_whisp_519_dom_css.py"), "-q"])
    if result == 0:
        print("WHISP519_DOM_CSS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
