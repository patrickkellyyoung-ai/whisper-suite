"""WHISP-539 acceptance: ui layout primitives (col/row/grid/card/split).

Run: python tests/v04/test_whisp_539_layouts.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.core import apply_patches, diff, h, render_html  # noqa: E402
from whisper_lang.ui.layouts import card, center, col, grid, row, spacer, split  # noqa: E402


def test_col_flex_column():
    html = render_html(col(h("p", None, "a"), h("p", None, "b"), gap=12))
    assert "display: flex" in html and "flex-direction: column" in html
    assert "gap: 12px" in html and "ui-col" in html
    assert html.index(">a<") < html.index(">b<")
    custom = render_html(col("x", gap="1rem", align="center", justify="space-between"))
    assert "gap: 1rem" in custom and "align-items: center" in custom
    assert "justify-content: space-between" in custom


def test_row_flex_row_wrap():
    html = render_html(row("a", "b", align="flex-start", wrap=True))
    assert "flex-direction: row" in html and "flex-wrap: wrap" in html
    assert "align-items: flex-start" in html
    plain = render_html(row("a"))
    assert "flex-wrap" not in plain


def test_grid_templates():
    html = render_html(grid("1", "2", "3", columns=3, gap=10))
    assert "display: grid" in html
    assert "grid-template-columns: repeat(3, 1fr)" in html and "gap: 10px" in html
    custom = render_html(grid("1", columns="200px 1fr", row_gap=4))
    assert "grid-template-columns: 200px 1fr" in custom and "row-gap: 4px" in custom


def test_card_sections():
    html = render_html(card(h("p", None, "body"), title="T", subtitle="S",
                            footer=h("small", None, "foot"), elevation=2))
    assert "ui-card" in html and "card-title" in html and ">T<" in html
    assert "card-subtitle" in html and "card-footer" in html and "foot" in html
    assert "box-shadow" in html
    bare = render_html(card("only"))
    assert "card-header" not in bare and "card-footer" not in bare and "only" in bare
    flat = render_html(card("x", elevation=0))
    assert "box-shadow: none" in flat


def test_split_ratios_and_orientation():
    html = render_html(split(h("p", None, "L"), h("p", None, "R"), ratio=(2, 1)))
    assert html.count("split-pane") == 2
    assert "flex-grow: 2" in html and "flex-grow: 1" in html
    assert "flex-direction: row" in html
    vert = render_html(split("a", "b", orientation="vertical"))
    assert "flex-direction: column" in vert


def test_spacer_and_center():
    html = render_html(spacer(24))
    assert "ui-spacer" in html and "width: 24px" in html and "height: 24px" in html
    c = render_html(center(h("p", None, "mid")))
    assert "align-items: center" in c and "justify-content: center" in c and "mid" in c


def test_props_passthrough_and_style_merge():
    html = render_html(row("x", id="toolbar", className="mine", gap=4))
    assert 'id="toolbar"' in html and "mine" in html and "ui-row" in html
    html2 = render_html(col("x", style={"gap": "99px", "background": "red"}))
    assert "gap: 99px" in html2 and "background: red" in html2  # user style wins per-key
    assert "display: flex" in html2  # layout keys survive the merge


def test_validation_errors():
    for fn in (
        lambda: col("x", align="middle"),
        lambda: row("x", justify="spread-out"),
        lambda: grid("x", columns=0),
        lambda: grid("x", columns=-2),
        lambda: grid("x", columns=""),
        lambda: grid("x", columns=True),
        lambda: card("x", elevation=9),
        lambda: split("only-one"),
        lambda: split("a", "b", ratio=(1, 0)),
        lambda: split("a", "b", ratio=(1,)),
        lambda: split("a", "b", ratio="wide"),
        lambda: split("a", "b", orientation="diagonal"),
        lambda: spacer("big"),
        lambda: col("x", gap=True),
    ):
        try:
            fn()
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError("expected ValueError/TypeError")


def test_nested_layouts_and_reconcile():
    def view(n):
        return col(
            card(f"count={n}", title="Counter"),
            row(h("button", None, "-"), h("button", None, "+")),
            split("L", "R", ratio=(3, 1)),
            gap=16)

    a, b = view(1), view(2)
    html = render_html(a)
    assert "ui-col" in html and "ui-card" in html and "count=1" in html
    assert apply_patches(a, diff(a, b)) == b


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-539 PASS: ui layouts ({len(tests)} tests) - col/row/grid/card/split")
    print("WHISP539_LAYOUTS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
