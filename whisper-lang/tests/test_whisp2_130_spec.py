"""Regression tests for the v2.0 language specification audit tool."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from whisper_lang.ecosystem.spec_v2 import KEYWORDS, SPEC_PATH, audit_spec

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "whisper_lang" / "ecosystem" / "spec_v2.py"


def test_official_spec_tracks_keywords_sections_and_parseable_examples():
    report = audit_spec(SPEC_PATH.read_text(encoding="utf-8"))
    assert report.ok, report.issues
    assert report.keyword_count == len(KEYWORDS)
    assert report.executable_examples == 5


def test_audit_detects_keyword_and_section_drift():
    text = SPEC_PATH.read_text(encoding="utf-8")
    report = audit_spec(text.replace("spec-keywords:", "spec-keywords: stale,", 1)
                        .replace("## 9. Lexer, parser, and diagnostics APIs", "## Diagnostics"))
    assert not report.ok
    assert any("keyword metadata drift" in item for item in report.issues)
    assert any("9. Lexer, parser, and diagnostics APIs" in item for item in report.issues)


def test_audit_parses_examples_and_rejects_broken_whisper_syntax():
    text = SPEC_PATH.read_text(encoding="utf-8")
    report = audit_spec(text.replace("return left + right", "return left + )", 1))
    assert not report.ok
    assert any("example 1 does not parse" in item for item in report.issues)


def test_spec_tool_runs_its_unit_suite_and_prints_pass_token():
    result = subprocess.run(
        [sys.executable, str(TOOL)], cwd=ROOT, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False, timeout=20,
    )
    assert result.returncode == 0, result.stdout
    assert "PASS: 24 lexer keywords and 5 parseable .wh examples" in result.stdout
    assert result.stdout.strip().endswith("WHISP2_130_R2_OK")
