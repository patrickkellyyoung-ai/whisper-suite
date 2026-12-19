"""Userscript packager (`whisper userscript app.wh` -> Tampermonkey `.user.js`) (WHISP-510)."""
from __future__ import annotations

import argparse
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence


@dataclass
class UserscriptMetadata:
    """Tampermonkey / Violentmonkey ==UserScript== header metadata."""

    name: str
    namespace: str = "https://whisper-lang.dev/"
    version: str = "0.1.0"
    description: str = "Compiled from Whisper (.wh)"
    matches: List[str] = field(default_factory=lambda: ["https://*/*"])
    grants: List[str] = field(default_factory=lambda: ["none"])
    run_at: str = "document-idle"


def render_userscript_header(meta: UserscriptMetadata) -> str:
    """Render a valid Tampermonkey `==UserScript==` metadata block."""
    lines = [
        "// ==UserScript==",
        f"// @name         {meta.name}",
        f"// @namespace    {meta.namespace}",
        f"// @version      {meta.version}",
        f"// @description  {meta.description}",
    ]
    for m in meta.matches:
        lines.append(f"// @match        {m}")
    for g in meta.grants:
        lines.append(f"// @grant        {g}")
    lines.append(f"// @run-at       {meta.run_at}")
    lines.append("// ==/UserScript==")
    return "\n".join(lines)


def _lower_wh_to_js_subset(wh_source: str) -> str:
    """Lower a clean Whisper (.wh) subset to ES2022 JS for userscripts."""
    out_lines: List[str] = []
    for raw in wh_source.splitlines():
        line = raw.strip()
        if not line or line.startswith("//") or line.startswith("#"):
            continue
        line = re.sub(r"^fn\s+([A-Za-z_]\w*)\s*\(([^)]*)\)\s*\{?", r"function \1(\2) {", line)
        line = re.sub(r"^let\s+mut\s+", "let ", line)
        line = re.sub(r"^let\s+", "const ", line)
        line = line.replace("print(", "console.log(")
        out_lines.append("    " + line)
    return "\n".join(out_lines)


def package_userscript(
    wh_source: str,
    meta: UserscriptMetadata,
    js_body: Optional[str] = None,
) -> str:
    """Package Whisper source (or pre-compiled JS) into a `.user.js` file."""
    header = render_userscript_header(meta)
    body = js_body if js_body is not None else _lower_wh_to_js_subset(wh_source)
    return (
        f"{header}\n\n"
        "(function() {\n"
        "    'use strict';\n"
        f"{body}\n"
        "})();\n"
    )


def build_userscript_file(
    wh_path: str | Path,
    out_path: Optional[str | Path] = None,
    meta: Optional[UserscriptMetadata] = None,
) -> Path:
    src = Path(wh_path)
    wh_text = src.read_text(encoding="utf-8")
    resolved_meta = meta or UserscriptMetadata(name=src.stem)
    dest = Path(out_path) if out_path else src.with_suffix(".user.js")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(package_userscript(wh_text, resolved_meta), encoding="utf-8")
    return dest


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is not None:
        parser = argparse.ArgumentParser(description="Package .wh into Tampermonkey .user.js")
        parser.add_argument("input", help="Input .wh file")
        parser.add_argument("-o", "--output", help="Output .user.js path")
        args = parser.parse_args(list(argv))
        out = build_userscript_file(args.input, args.output)
        print(f"Wrote {out}")
        return 0

    with tempfile.TemporaryDirectory() as tmp:
        wh = Path(tmp) / "highlight.wh"
        wh.write_text('fn main() {\n  let msg = "Whisper active"\n  print(msg)\n}\nmain()\n', encoding="utf-8")
        out = build_userscript_file(
            wh,
            meta=UserscriptMetadata(name="Whisper Highlighter", matches=["https://example.com/*"]),
        )
        content = out.read_text(encoding="utf-8")
        assert "// ==UserScript==" in content
        assert "// @match        https://example.com/*" in content
        assert "console.log(msg)" in content
    print("WHISP-510 USERSCRIPT PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
