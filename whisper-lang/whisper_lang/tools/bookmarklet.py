"""One-click Bookmarklet packager for Whisper Lang (WHISP-511).

Packages compiled JS or ``.wh`` scripts into a ``javascript:(function(){...})();``
bookmarklet URI with comment stripping, whitespace collapsing, and URL encoding.
"""

from __future__ import annotations

import re
import tempfile
import urllib.parse
from pathlib import Path
from typing import Optional


def minify_js_for_bookmarklet(js_code: str) -> str:
    """Strip comments and collapse whitespace for bookmarklet packaging."""
    # Remove /* ... */ block comments
    cleaned = re.sub(r"/\*[\s\S]*?\*/", "", js_code)
    # Remove // line comments (only when preceded by start-of-line or whitespace)
    cleaned = re.sub(r"(^|\s)//[^\n]*", r"\1", cleaned, flags=re.MULTILINE)
    # Collapse runs of whitespace
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned.startswith("(function"):
        cleaned = f"(function(){{{cleaned}}})();"
    return cleaned


def package_bookmarklet(js_code: str) -> str:
    """Return a ``javascript:...`` bookmarklet URI from JS source."""
    iife = minify_js_for_bookmarklet(js_code)
    encoded = urllib.parse.quote(iife, safe="();{},=.'\"!")
    return f"javascript:{encoded}"


def package_wh_file(wh_path: Path | str, out_path: Optional[Path | str] = None) -> str:
    """Package a ``.wh`` file into a ``javascript:...`` bookmarklet URI."""
    src = Path(wh_path).read_text(encoding="utf-8")
    # Convert simple Whisper print("...") / let x = ... into JS if needed
    js_lines = []
    for raw_line in src.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("print(") and line.endswith(")"):
            js_lines.append(f"console.log({line[6:-1]});")
        elif line.startswith("let "):
            js_lines.append(f"const {line[4:]};")
        else:
            js_lines.append(line if line.endswith(";") else f"{line};")

    uri = package_bookmarklet("\n".join(js_lines))
    if out_path is not None:
        Path(out_path).write_text(uri, encoding="utf-8")
    return uri


def main() -> int:
    js = """
    // Highlight headings
    /* block comment */
    const hs = document.querySelectorAll('h1');
    hs.forEach(h => h.style.outline = '2px solid red');
    """
    uri = package_bookmarklet(js)
    assert uri.startswith("javascript:(function(){")
    assert uri.endswith("})();")
    assert "Highlight headings" not in uri
    assert "block comment" not in uri

    with tempfile.TemporaryDirectory(prefix="whisp_bm_") as tmp:
        wh_file = Path(tmp) / "app.wh"
        out_file = Path(tmp) / "app.bookmarklet.txt"
        wh_file.write_text('let msg = "hi"\nprint(msg)\n', encoding="utf-8")
        wh_uri = package_wh_file(wh_file, out_file)
        assert wh_uri.startswith("javascript:")
        assert out_file.read_text(encoding="utf-8") == wh_uri

    print("WHISP-511_BOOKMARKLET_PASS: JS & .wh bookmarklet packaging verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
