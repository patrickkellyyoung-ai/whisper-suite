"""WHISP-476 acceptance: web.chart(data, kind="line"|"bar") real behaviour."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from whisper_lang.web.chart_widget import chart  # noqa: E402


def test_line_chart_has_polyline_and_points():
    out = chart([1, 3, 2], kind="line", widget_id="c1")
    assert out.startswith("<h3") is False
    assert 'data-wh-kind="line"' in out and 'id="c1"' in out
    assert out.count('class="wh-point"') == 3
    assert 'points="' in out and out.count(",") >= 3
    assert "<title>1: 3</title>" in out


def test_bar_chart_one_rect_per_value_with_scaled_heights():
    out = chart({"a": 4, "b": -2}, kind="bar")
    assert out.count('class="wh-bar"') == 2
    assert 'data-index="0"' in out and "<title>a: 4</title>" in out
    assert "<title>b: -2</title>" in out
    # Negative bar must hang below zero: its y is above the zero line of positive bar.
    import re
    ys = [float(m) for m in re.findall(r'class="wh-bar"[^>]*?y="([\d.]+)"', out)]
    assert ys[0] < ys[1]


def test_labels_are_escaped():
    out = chart({"<x>": 1}, kind="bar")
    assert "&lt;x&gt;" in out and "<x>" not in out


def test_title_rendered_when_given():
    out = chart([1, 2], kind="line", title="Sales")
    assert '<h3 class="wh-chart-title">Sales</h3>' in out


def test_rejects_bad_kind_and_non_numeric():
    for bad_kind in ("pie", ""):
        try:
            chart([1], kind=bad_kind)
        except ValueError:
            continue
        raise AssertionError(f"kind {bad_kind!r} should raise")
    try:
        chart(["x"])
    except TypeError:
        pass
    else:
        raise AssertionError("non-numeric value should raise TypeError")


def test_rejects_empty_data():
    try:
        chart([])
    except ValueError:
        return
    raise AssertionError("empty data should raise ValueError")


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
    print(f"WHISP-476 chart_widget: PASS {len(tests)}/{len(tests)} tests")
