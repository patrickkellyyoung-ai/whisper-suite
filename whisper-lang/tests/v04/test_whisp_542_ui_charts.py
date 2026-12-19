"""WHISP-542 acceptance: ui.line_chart/bar_chart/pie_chart/sparkline.

Run: python tests/v04/test_whisp_542_ui_charts.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.core import Renderer, apply_patches, diff, render_html  # noqa: E402
from whisper_lang.ui.charts import bar_chart, line_chart, pie_chart, sparkline  # noqa: E402


def test_line_chart_vnode_and_geometry():
    node = line_chart([("sales", [1, 2, 3], [10, 25, 40])], title="Growth")
    assert node.tag == "svg"
    html = render_html(node)
    assert "Growth" in html and "sales" in html
    m = re.search(r'<polyline[^>]*points="([^"]+)"', html)
    pts = [tuple(float(x) for x in p.split(",")) for p in m.group(1).split()]
    assert len(pts) == 3 and pts[0][1] > pts[1][1] > pts[2][1]
    assert html.count("<circle") == 3


def test_line_chart_multi_series_palette():
    html = render_html(line_chart([("a", [1, 2]), ("b", [2, 1])]))
    assert html.count("<polyline") == 2
    assert "#2563eb" in html and "#dc2626" in html


def test_bar_chart_dict_and_labels():
    html = render_html(bar_chart({"EU": 10, "US": 20}))
    assert html.count("<rect") >= 2
    assert ">EU<" in html and ">US<" in html
    assert ">10<" in html or 'fill="#2563eb"' in html
    html2 = render_html(bar_chart(["a", "b"], [5, -3]))
    assert ">a<" in html2 and ">b<" in html2


def test_sparkline_minimal():
    node = sparkline([3, 1, 4, 1, 5])
    html = render_html(node)
    assert html.count("<polyline") == 1
    m = re.search(r'points="([^"]+)"', html)
    pts = [tuple(float(x) for x in p.split(",")) for p in m.group(1).split()]
    assert len(pts) == 5
    # value 5 is max -> highest point (smallest pixel y); values 1 are minima
    assert pts[-1][1] == min(p[1] for p in pts)
    assert pts[1][1] == max(p[1] for p in pts)


def test_pie_chart_slices_percents_and_titles():
    html = render_html(pie_chart({"A": 1, "B": 1, "C": 2}))
    assert html.count("<path") == 3
    assert "A: 1 (25.0%)" in html and "C: 2 (50.0%)" in html
    assert ">25%<" in html and ">50%<" in html


def test_pie_donut_and_single_slice():
    donut = render_html(pie_chart({"A": 3, "B": 1}, donut=True))
    assert donut.count("<path") == 2
    # donut slice path contains two arc commands (outer + inner)
    first_path = re.search(r'<path d="([^"]+)"', donut).group(1)
    assert first_path.count(" A ") == 2
    single = render_html(pie_chart({"only": 5}))
    assert "<circle" in single and "only: 5 (100.0%)" in single
    single_donut = render_html(pie_chart({"only": 5}, donut=True))
    assert "<circle" in single_donut and 'stroke-width' in single_donut


def test_charts_reconcile_in_renderer():
    r = Renderer()
    r.render(line_chart([("s", [1, 2, 3])]))
    patches = r.render(line_chart([("s", [3, 2, 1])]))
    assert patches  # geometry changed -> patches produced
    # direct diff/apply invariant on chart trees
    a = bar_chart({"x": 1, "y": 2})
    b = bar_chart({"x": 3, "y": 2, "z": 9})
    assert apply_patches(a, diff(a, b)) == b


def test_validation_errors():
    for fn in (
        lambda: line_chart([]),
        lambda: line_chart([("s", [1, 2], [1])]),
        lambda: line_chart([("s", [float("nan")], [1.0])]),
        lambda: bar_chart({}),
        lambda: bar_chart(["a"], [1, 2]),
        lambda: bar_chart(["a"], [float("inf")]),
        lambda: sparkline([1]),
        lambda: sparkline([float("nan"), float("inf")]),
        lambda: pie_chart({}),
        lambda: pie_chart({"a": -1, "b": 2}),
        lambda: pie_chart({"a": 0, "b": 0}),
        lambda: pie_chart(["a"], [1, 2]),
    ):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


def test_line_drops_nonfinite_points():
    html = render_html(line_chart([("s", [1, 2, 3], [1.0, float("nan"), 3.0])]))
    m = re.search(r'points="([^"]+)"', html)
    assert len(m.group(1).split()) == 2


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-542 PASS: ui charts ({len(tests)} tests) - line/bar/pie/sparkline VNodes")
    print("WHISP542_UI_CHARTS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
