"""Tests for userscript packager (WHISP-510)."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from whisper_lang.tools.userscript import UserscriptMetadata, build_userscript_file


def test_build_userscript_generates_valid_tampermonkey_file(tmp_path: Path) -> None:
    wh_file = tmp_path / "banner.wh"
    wh_file.write_text(
        'fn init() {\n  let title = "Hello Whisper"\n  print(title)\n}\ninit()\n',
        encoding="utf-8",
    )
    meta = UserscriptMetadata(
        name="Banner Injector",
        version="1.2.3",
        matches=["https://news.ycombinator.com/*"],
        grants=["GM_addStyle"],
    )
    out = build_userscript_file(wh_file, meta=meta)
    assert out.name == "banner.user.js"
    text = out.read_text(encoding="utf-8")
    assert "// ==UserScript==" in text
    assert "// @name         Banner Injector" in text
    assert "// @version      1.2.3" in text
    assert "// @match        https://news.ycombinator.com/*" in text
    assert "// @grant        GM_addStyle" in text
    assert "// ==/UserScript==" in text
    assert "'use strict';" in text
    assert "function init()" in text
    assert "console.log(title)" in text
