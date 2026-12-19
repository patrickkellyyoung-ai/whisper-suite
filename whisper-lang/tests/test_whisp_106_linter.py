"""WHISP-106: Test standalone linter (`whisper lint`) on positive & negative fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.linter import lint_source


def test_linter_all_rules() -> None:
    bad_src = """
fn demo() -> int:
    let x = 10
    let x = 20
    let y = x + 0
    return x
    let dead = 1
"""
    findings = lint_source(bad_src)
    rules = {f.rule for f in findings}
    assert "shadowing" in rules
    assert "redundant-expr" in rules
    assert "unreachable-code" in rules
    assert "unused-var" in rules

    clean_src = """
fn clean() -> int:
    let a = 5
    return a
"""
    assert lint_source(clean_src) == []


if __name__ == "__main__":
    test_linter_all_rules()
    print("WHISP-106 PASS: Linter detected all 4 rules and passed clean fixture.")
