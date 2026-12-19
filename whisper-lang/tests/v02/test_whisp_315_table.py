"""WHISP-315 acceptance: aligned multi-column tables & progress bars."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.table_lib import (  # noqa: E402
    TableError, display_width, progress_bar, render_table, sparkline,
)

HEADERS = ["Name", "Qty", "City"]
ROWS = [("apples", 3, "Oslo"), ("pears", 1250, "Bergen"), ("figs", 7, "Ålesund")]


def test_ascii_table_auto_alignment():
    out = render_table(HEADERS, ROWS, style="ascii")
    lines = out.splitlines()
    assert lines[0] == "+--------+------+---------+"
    assert lines[1] == "| Name   |  Qty | City    |"
    assert "| apples |    3 | Oslo    |" in lines
    assert "| pears  | 1250 | Bergen  |" in lines
    # All lines equal display length (aligned rectangle).
    assert len({len(l) for l in lines}) == 1
    assert lines[-1].startswith("+")


def test_unicode_table_and_title():
    out = render_table(HEADERS, ROWS, style="unicode", title="Stock")
    lines = out.splitlines()
    assert lines[0] == "Stock"
    assert lines[1].startswith("┌") and lines[1].endswith("┐")
    assert lines[2].startswith("│") and "Qty" in lines[2]
    assert lines[-1].startswith("└") and lines[-1].endswith("┘")
    assert "1250" in out and "Ålesund" in out


def test_markdown_style():
    out = render_table(["A", "B"], [[1, "x"]], style="markdown")
    lines = out.splitlines()
    assert lines[0] == "| A | B |"
    assert lines[1].startswith("|") and "---" in lines[1]
    assert lines[2] == "| 1 | x |"


def test_multiline_cells_and_explicit_aligns():
    out = render_table(["Note", "V"], [["line1\nline2", "9"]],
                       aligns=["center", "left"], style="ascii")
    assert "| line1 | 9 |" in out and "| line2 |   |" in out


def test_max_width_truncates_with_ellipsis():
    out = render_table(["Longheadername", "Anotherheader"],
                       [["averylongcellvalue", "short"]],
                       style="ascii", max_width=24)
    assert all(len(l) <= 24 for l in out.splitlines())
    assert "…" in out


def test_cjk_display_width_alignment():
    assert display_width("你好") == 4 and display_width("ab") == 2
    out = render_table(["Name", "V"], [["你好世界", 1], ["ab", 22]], style="ascii")
    lines = out.splitlines()
    assert len({display_width(l) for l in lines}) == 1  # rectangle in display cells


def test_progress_bar():
    assert progress_bar(0.5, width=10) == "[█████░░░░░] 50%"
    assert progress_bar(0, width=4, style="ascii") == "[----] 0%"
    assert progress_bar(1, width=4) == "[████] 100%"
    assert progress_bar(1.7, width=4) == "[████] 100%"   # clamped
    assert progress_bar(-0.5, width=4) == "[░░░░] 0%"     # clamped
    assert progress_bar(0.25, width=8, label="job") == "[██░░░░░░] job 25%"
    assert progress_bar(1 / 3, width=3, show_percent=False) == "[█░░]"


def test_sparkline():
    assert sparkline([0, 5, 10]) == "▁▅█"
    assert sparkline([3, 3, 3]) == "▄▄▄"  # flat: mid block repeated
    assert sparkline([10], ) == "▄"
    assert len(sparkline([1, 2, 3, 4])) == 4


def test_invalid_inputs():
    with pytest.raises(TableError):
        render_table([], [])
    with pytest.raises(TableError):
        render_table(["A"], [[1, 2]])  # ragged row
    with pytest.raises(TableError):
        render_table(["A"], [[1]], style="fancy")
    with pytest.raises(TableError):
        render_table(["A"], [[1]], aligns=["sideways"])
    with pytest.raises(TableError):
        progress_bar(0.5, width=0)
    with pytest.raises(TableError):
        progress_bar(float("nan"))
    with pytest.raises(TableError):
        sparkline([])
    with pytest.raises(TableError):
        sparkline(["x"])


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: ascii/unicode/markdown tables aligned (incl. multiline, CJK, truncation); bars & sparklines")
        print("WHISP-315 PASS: std.table ASCII/Unicode pretty table & progress bar")
    raise SystemExit(rc)
