"""Tests for the APEX v2.0 quickstart generator (APEX2-116)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import docs_v2 as dv  # noqa: E402


@pytest.fixture
def root(tmp_path):
    (tmp_path / "apex" / "multimodal").mkdir(parents=True)
    (tmp_path / "apex" / "multimodal" / "docs_v2.py").write_text("# real file\n")
    (tmp_path / "run.bat").write_text("@echo off\n")
    return tmp_path


def sections():
    return [
        dv.Section("Install dependencies", "Get the Python environment ready.", (
            dv.Step("Create the venv", command="python -m venv .venv",
                    files=("run.bat",)),
            dv.Step("Install requirements"),
        )),
        dv.Section("First run", "Start the studio and open the page.", (
            dv.Step("Launch", command="run.bat",
                    files=("apex/multimodal/docs_v2.py",)),
        )),
    ]


def test_slugify_basic():
    assert dv.slugify("First Run!") == "first-run"


def test_slugify_collapses_spaces_and_strips():
    assert dv.slugify("  Install   the  App ") == "install-the-app"


def test_validate_requires_sections():
    with pytest.raises(dv.DocError):
        dv.validate_sections([])


def test_validate_requires_steps():
    with pytest.raises(dv.DocError, match="no steps"):
        dv.validate_sections([dv.Section("Empty", "x", ())])


def test_validate_requires_title():
    with pytest.raises(dv.DocError):
        dv.validate_sections([dv.Section("  ", "x", (dv.Step("a"),))])


def test_validate_rejects_duplicate_anchors():
    s = dv.Section("Same", "x", (dv.Step("a"),))
    with pytest.raises(dv.DocError, match="unique"):
        dv.validate_sections([s, dv.Section("same!", "y", (dv.Step("b"),))])


def test_toc_lists_every_section_with_anchor():
    toc = dv.build_toc(sections())
    assert "- [Install dependencies](#install-dependencies)" in toc
    assert "- [First run](#first-run)" in toc


def test_check_links_finds_none_when_files_exist(root):
    assert dv.check_links(sections(), root) == []


def test_check_links_reports_missing_file(root):
    bad = [dv.Section("X", "y", (dv.Step("s", files=("nope/missing.py",)),))]
    assert dv.check_links(bad, root) == ["nope/missing.py"]


def test_check_links_deduplicates(root):
    bad = [dv.Section("X", "y", (
        dv.Step("a", files=("gone.txt",)),
        dv.Step("b", files=("gone.txt",)),
    ))]
    assert dv.check_links(bad, root) == ["gone.txt"]


def test_render_contains_title_toc_and_numbered_steps(root):
    md = dv.render(sections(), "APEX v2.0 Quickstart", root)
    assert md.startswith("# APEX v2.0 Quickstart")
    assert "## Contents" in md
    assert "1. Create the venv" in md
    assert "2. Install requirements" in md
    assert "1. Launch" in md


def test_render_includes_commands_in_code_blocks(root):
    md = dv.render(sections(), "T", root)
    assert "```\n   python -m venv .venv\n   ```" in md


def test_render_lists_file_references(root):
    md = dv.render(sections(), "T", root)
    assert "Files: `apex/multimodal/docs_v2.py`" in md


def test_render_refuses_broken_references(root):
    bad = [dv.Section("X", "y", (dv.Step("s", files=("ghost.py",)),))]
    with pytest.raises(dv.DocError, match="ghost.py"):
        dv.render(bad, "T", root)


def test_render_allows_broken_when_asked(root):
    bad = [dv.Section("X", "y", (dv.Step("s", files=("ghost.py",)),))]
    md = dv.render(bad, "T", root, allow_broken=True)
    assert "ghost.py" in md


def test_render_numbering_restarts_per_section(root):
    md = dv.render(sections(), "T", root)
    assert md.count("1. ") == 2


def test_render_ends_with_single_newline(root):
    md = dv.render(sections(), "T", root)
    assert md.endswith("\n") and not md.endswith("\n\n")


def test_render_strips_intro_whitespace(root):
    secs = [dv.Section("A", "\n  padded intro  \n", (dv.Step("go"),))]
    md = dv.render(secs, "T", root)
    assert "padded intro" in md
    assert "  padded" not in md


def test_word_count_counts_words():
    assert dv.word_count("# Hello there\n\nworld") == 3


def test_word_count_empty():
    assert dv.word_count("") == 0


def test_render_is_deterministic(root):
    assert dv.render(sections(), "T", root) == dv.render(sections(), "T", root)


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("APEX2-116-R2 PASS")
    raise SystemExit(code)
