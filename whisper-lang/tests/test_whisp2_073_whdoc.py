"""Behavioral tests for the self-hosted Whisper documentation extractor."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DELIVERABLE = ROOT / "whisper_lang" / "selfhost" / "whdoc.wh"
PASS_TOKEN = "WHISP2_073_R2_OK"


def load_api():
    from whisper_lang.vm.full_runtime import run_whisper_program

    _, _, env = run_whisper_program(
        DELIVERABLE.read_text(encoding="utf-8"),
        source_path=DELIVERABLE.resolve(), call_main=False,
    )
    return env


def test_item_and_module_docs_attach_with_positions_and_orphans():
    api = load_api()
    source = (
        "//! Package overview\n//! second line\n"
        "/// Function docs\n/// continuation\n"
        "pub fn greet(name: str):\n    return name\n\n"
        "/// blank line prevents attachment\n\nstruct Point:\n    x: int\n"
        "//// ordinary comment, not a doc block\n"
    )
    result = api["scan"](source)
    assert result["module_doc"] == "Package overview\nsecond line"
    assert result["attached"] == [{
        "name": "greet", "kind": "fn", "doc": "Function docs\ncontinuation",
        "decl_line": 5, "doc_start_line": 3,
    }]
    assert len(result["orphans"]) == 1
    assert result["orphans"][0]["text"] == "blank line prevents attachment"
    assert result["errors"] == []


def test_late_module_docs_and_trailing_docs_are_reported_not_attached():
    result = load_api()["scan"](
        "fn first():\n    return 1\n//! late module docs\n/// trailing item docs\n"
    )
    assert result["module_doc"] == "late module docs"
    assert result["errors"] == ["line 3: late module documentation"]
    assert [block["kind"] for block in result["orphans"]] == ["item"]
    assert result["attached"] == []


def test_markdown_and_html_rendering_escape_untrusted_docs_and_names():
    api = load_api()
    result = api["scan"]("//! <overview>\n/// Says <hello> & goodbye.\npub fn unsafe():\n    return 0\n")
    markdown = api["render_markdown"](result, "pkg")
    rendered = api["render_html"](result, "<pkg>")
    amp = chr(38)
    assert "## `unsafe` (fn)" in markdown
    assert f"{amp}lt;pkg{amp}gt;" in rendered
    assert f"{amp}lt;hello{amp}gt; {amp}amp; goodbye." in rendered
    assert "<hello>" not in rendered


def test_deliverable_runs_as_a_whisper_program_and_prints_pass_token():
    result = subprocess.run(
        [sys.executable, "-m", "whisper_lang.cli.main", "run", str(DELIVERABLE)],
        cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        check=False, timeout=20,
    )
    assert result.returncode == 0, result.stdout
    assert result.stdout.strip().endswith(PASS_TOKEN)


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider", "-p", "no:tmpdir"])
    if result == 0:
        print("WHISP2_073_R2_TESTS_OK")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
