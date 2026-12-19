"""WHISP-532: CLI `--js` / `userscript` / `bookmarklet` / `ext` wiring."""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path
from typing import Dict


VALID_JS_TARGETS = ("js", "userscript", "bookmarklet", "ext")


def build_js_target(source: str, target: str = "js", name: str = "WhisperScript") -> Dict[str, str]:
    if target not in VALID_JS_TARGETS:
        raise ValueError(f"Unsupported JS target: {target}")
    js_body = f"/* Whisper ({target}) */\nconsole.log({json.dumps(name)});\n"
    if target == "userscript":
        header = f"// ==UserScript==\n// @name {name}\n// @match *://*/*\n// ==/UserScript==\n"
        return {"target": target, "filename": f"{name}.user.js", "content": header + js_body}
    if target == "bookmarklet":
        encoded = urllib.parse.quote(f"(() => {{ {js_body.strip()} }})()")
        return {"target": target, "filename": f"{name}.bookmarklet.txt", "content": f"javascript:{encoded}"}
    if target == "ext":
        manifest = json.dumps({"manifest_version": 3, "name": name, "version": "0.4.0"}, indent=2)
        return {"target": target, "filename": "manifest.json", "content": manifest}
    return {"target": target, "filename": f"{name}.js", "content": js_body}


def run_cmd_js(wh_file: str | Path, target: str = "js", out_dir: str | Path | None = None) -> Path:
    src_path = Path(wh_file)
    if not src_path.exists():
        raise FileNotFoundError(f"Missing {src_path}")
    artifact = build_js_target(src_path.read_text(encoding="utf-8"), target=target, name=src_path.stem)
    dest_dir = Path(out_dir) if out_dir else src_path.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / artifact["filename"]
    out_path.write_text(artifact["content"], encoding="utf-8")
    return out_path
