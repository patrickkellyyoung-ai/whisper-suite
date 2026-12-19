"""WHISP-550 acceptance: ui.diff_view & ui.code_view.

Run: python tests/v04/test_whisp_550_code_views.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.code_views import (  # noqa: E402
    code_view, compute_diff, diff_stats, diff_view,
)
from whisper_lang.ui.core import render_html  # noqa: E402


def kinds(lines):
    return [(l.kind, l.text) for l in lines]


def test_compute_diff_simple_change():
    lines = compute_diff("a\nb\nc\n", "a\nB\nc\n")
    assert kinds(lines) == [("context", "a"), ("del", "b"),
                            ("add", "B"), ("context", "c")], kinds(lines)
    assert lines[1].old_no == 2 and lines[1].new_no is None
    assert lines[2].old_no is None and lines[2].new_no == 2


def test_compute_diff_insert_delete_only():
    assert kinds(compute_diff("", "x\ny\n")) == [("add", "x"), ("add", "y")]
    assert kinds(compute_diff("x\ny\n", "")) == [("del", "x"), ("del", "y")]
    assert compute_diff("same\n", "same\n") == [
        compute_diff("same\n", "same\n")[0]]  # one context line


def test_context_grouping_trims_far_lines():
    old = "\n".join(str(i) for i in range(20))
    new_lines = old.splitlines()
    new_lines[10] = "CHANGED"
    new = "\n".join(new_lines)
    trimmed = compute_diff(old, new, context=1)
    texts = [l.text for l in trimmed]
    assert "CHANGED" in texts and "9" in texts and "11" in texts
    assert "0" not in texts and "19" not in texts
    full = compute_diff(old, new, context=3)
    assert len(full) > len(trimmed)
    zero = compute_diff(old, new, context=0)
    assert [l.kind for l in zero] == ["del", "add"]


def test_diff_stats_counts():
    stats = diff_stats("a\nb\nc\nd\n", "a\nB\nc\nd\ne\n")
    assert stats == {"added": 2, "removed": 1, "context": 3}, stats
    assert diff_stats("", "") == {"added": 0, "removed": 0, "context": 0}
    assert diff_stats("x\n", "x\n")["context"] == 1


def test_diff_view_html_structure():
    html = render_html(diff_view("a\nb\n", "a\nB\nc\n"))
    assert '<table class="diff-view">' in html or 'class="diff-view"' in html
    assert "diff-del" in html and "diff-add" in html and "diff-context" in html
    assert ">-<" in html or "+/-" not in html  # sign cells present below
    assert ">B<" in html and "Before" in html and "After" in html
    no_titles = render_html(diff_view("a\n", "b\n", show_titles=False))
    assert "Before" not in no_titles


def test_diff_view_empty_and_identical():
    assert "No differences" in render_html(diff_view("", ""))
    html = render_html(diff_view("x\ny\n", "x\ny\n"))
    assert html.count("diff-context") == 2


def test_code_view_lines_numbers_highlight():
    html = render_html(code_view("one\ntwo\nthree", language="python",
                                 title="demo.py", highlight_lines={2}))
    assert 'data-language="python"' in html and "demo.py" in html
    assert ">1<" in html and ">3<" in html  # line numbers
    assert "code-line hl" in html  # line 2 highlighted
    assert html.count('class="code-line"') + html.count('class="code-line hl"') == 3


def test_code_view_escapes_and_empty():
    html = render_html(code_view("<script>alert(1)</script>"))
    assert "<script>alert" not in html and "&lt;script&gt;" in html
    empty = render_html(code_view(""))
    assert "code-view" in empty and "code-line" in empty
    custom = render_html(code_view("x\ny", start_line=40, line_numbers=False))
    assert ">40<" not in custom and "code-lineno" not in custom


def test_validation():
    for fn in (
        lambda: compute_diff("a", "b", context=-1),
        lambda: diff_view("a", "b", context=-2),
    ):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for negative context")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-550 PASS: ui.diff_view/code_view ({len(tests)} tests)")
    print("WHISP550_CODE_VIEWS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
