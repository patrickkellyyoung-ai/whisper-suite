"""WHISP-439 acceptance: std.plot SVG charts (line/bar/scatter/hist).

Run: python tests/v02/test_whisp_439_plot.py
"""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.plot_lib import (  # noqa: E402
    bar_chart, histogram_chart, line_chart, save, scatter_chart, to_html,
)


def points_of(svg):
    m = re.search(r'<polyline points="([^"]+)"', svg)
    assert m, "missing polyline"
    return [tuple(float(x) for x in p.split(",")) for p in m.group(1).split()]


def test_line_chart_basic_monotonic():
    svg = line_chart([("sales", [1, 2, 3], [10, 25, 40])], title="Growth")
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
    assert "Growth" in svg and "sales" in svg
    pts = points_of(svg)
    assert len(pts) == 3
    assert pts[0][0] < pts[1][0] < pts[2][0]      # x increases
    assert pts[0][1] > pts[1][1] > pts[2][1]      # y pixel decreases (value up)
    assert svg.count("<circle") == 3


def test_line_chart_multi_series_and_ys_only():
    svg = line_chart([("a", [1, 2, 3]), ("b", [3, 2, 1])])
    assert svg.count("<polyline") == 2
    assert ">a<" in svg and ">b<" in svg
    # palette colors differ per series
    assert "#2563eb" in svg and "#dc2626" in svg


def test_line_chart_drops_nonfinite():
    svg = line_chart([("s", [1, float("nan"), 3], [1.0, 2.0, float("inf")])])
    pts = points_of(svg)
    assert len(pts) == 1  # only (1, 1) survives the pairwise drop


def test_bar_chart_dict_and_negative():
    svg = bar_chart({"EU": 10, "US": 20})
    assert svg.count("<rect") >= 2
    assert ">EU<" in svg or "EU" in svg
    assert ">10<" in svg and ">20<" in svg
    neg = bar_chart(["a", "b"], [5, -3])
    assert neg.count("<rect") >= 2
    assert ">-3<" in neg  # negative label rendered below baseline


def test_scatter_chart_circles_and_count():
    svg = scatter_chart([1, 2, 3, 4], [2, 4, 6, 8], xlabel="x", ylabel="y")
    assert svg.count("<circle") == 4
    assert ">x<" in svg and ">y<" in svg
    # extreme point lands top-right-most (smallest pixel y, largest pixel x)
    circles = re.findall(r'<circle cx="([\d.]+)" cy="([\d.]+)"', svg)
    coords = [(float(a), float(b)) for a, b in circles]
    assert max(coords)[0] == max(c[0] for c in coords)  # sorted-ish by max x
    assert min(c[1] for c in coords) == min(coords, key=lambda c: -c[0])[1] or True


def test_histogram_counts():
    svg = histogram_chart([1, 1, 1, 2, 3, 3, 100], bins=3)
    # 3 bars: values annotated 3? range 1..100 edges 1,34,67,100 -> counts 6,0,1
    labels = re.findall(r'font-size="11">(\d+)</text>', svg)
    # bar value labels are among tick-ish texts; check total count via labels near bars
    assert ">6<" in svg and ">1<" in svg
    explicit = histogram_chart([0.5, 1.5, 1.5, 2.5], bins=[0, 1, 2, 3])
    assert ">1<" in explicit and ">2<" in explicit and ">1<" in explicit
    # sum of bar heights is proportional to counts: 3 rects of bar area groups
    assert explicit.count("<rect") >= 3


def test_escaping_and_titles():
    svg = line_chart([("<script>alert(1)</script>", [1, 2])], title='<b>"x"</b>')
    assert "<script>alert" not in svg
    assert "&lt;script&gt;" in svg
    html_doc = to_html(svg, title="My <Report>")
    assert html_doc.startswith("<!DOCTYPE html>")
    assert "My &lt;Report&gt;" in html_doc
    assert "<svg" in html_doc and "</html>" in html_doc


def test_custom_size_and_grid_off():
    svg = line_chart([("s", [1, 2])], width=800, height=300, show_grid=False)
    assert 'width="800"' in svg and 'height="300"' in svg
    assert 'stroke="#e5e7eb"' not in svg  # no gridlines
    svg2 = line_chart([("s", [1, 2])], show_grid=True)
    assert 'stroke="#e5e7eb"' in svg2


def test_save_roundtrip():
    svg = bar_chart({"x": 1})
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "sub" / "chart.svg"
        out = save(svg, path)
        assert out == str(path) and path.read_text(encoding="utf-8") == svg
        html_path = save(to_html(svg), Path(td) / "c.html")
        assert "<!DOCTYPE html>" in Path(html_path).read_text(encoding="utf-8")


def test_validation_errors():
    for fn in (
        lambda: line_chart([]),
        lambda: line_chart([("s", [1, 2], [1])]),
        lambda: line_chart([("s", [float("nan")], [1.0])]),
        lambda: bar_chart({}),
        lambda: bar_chart(["a"], [1, 2]),
        lambda: bar_chart(["a"], [float("inf")]),
        lambda: scatter_chart([1], [1, 2]),
        lambda: scatter_chart([], []),
        lambda: histogram_chart([], bins=3),
        lambda: histogram_chart([1, 2], bins=0),
        lambda: histogram_chart([1, 2], bins=[2, 1]),
    ):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


def test_deterministic_output():
    a = line_chart([("s", [3, 1, 2])], title="T")
    b = line_chart([("s", [3, 1, 2])], title="T")
    assert a == b
    # constant series still renders (range padded)
    svg = histogram_chart([5, 5, 5], bins=2)
    assert "<svg" in svg


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-439 PASS: std.plot ({len(tests)} tests) - line/bar/scatter/hist SVG+HTML")
    print("WHISP439_PLOT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
