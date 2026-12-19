"""Tests for JS minifier & dead-code tree-shaker (WHISP-515)."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from whisper_lang.codegen.js_minify import minify_and_shake


def test_tree_shakes_dead_functions_and_preserves_strings_and_header() -> None:
    src = (
        "// ==UserScript==\n"
        "// @name         Demo\n"
        "// ==/UserScript==\n"
        "function deadOne(a) {\n"
        "    return a + 1;\n"
        "}\n"
        "function deadTwo(b) {\n"
        "    return deadOne(b);\n"
        "}\n"
        "function liveFn(name) {\n"
        "    /* block comment */\n"
        '    return "hello // not a comment " + name;\n'
        "}\n"
        "console.log(liveFn('world'));\n"
    )
    out = minify_and_shake(src)
    assert "// ==UserScript==" in out
    assert "// ==/UserScript==" in out
    assert "deadOne" not in out
    assert "deadTwo" not in out
    assert "liveFn" in out
    assert "hello // not a comment " in out
    assert "block comment" not in out
    assert len(out) < len(src)
