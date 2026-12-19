"""WHISP-487: metric cards render a value, a delta, and a sparkline."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.metric_widget import MetricError, metric


def test_card_shows_value_delta_and_scaled_sparkline():
    card = metric("Queue depth", 8, [1, 3, 2, 6], delta=2, unit="jobs")
    assert "<h3>Queue depth</h3>" in card
    assert "8" in card
    assert "jobs" in card
    assert 'data-direction="up"' in card
    assert "+2" in card
    assert 'points="' in card
    # The last sample is the max, so the polyline ends at the top of the viewBox.
    points = card.split('points="', 1)[1].split('"', 1)[0].split()
    assert points[-1].endswith(",0.0") or points[-1].endswith(",0")
    assert points[0].startswith("0.0,") or points[0].startswith("0,")


def test_flat_series_and_escaped_label():
    flat = metric("Load", 4, [2, 2, 2], delta=0)
    assert 'data-direction="flat"' in flat
    points = flat.split('points="', 1)[1].split('"', 1)[0].split()
    ys = [float(point.split(",")[1]) for point in points]
    assert len(set(ys)) == 1
    escaped = metric('A & B <tag>', 1, [0, 1])
    assert "A &amp; B &lt;tag&gt;" in escaped
    assert "<tag>" not in escaped


def test_blank_label_and_short_series_fail():
    try:
        metric("  ", 1, [1, 2])
        raise AssertionError("a blank label must fail")
    except MetricError as exc:
        assert "label" in str(exc)
    try:
        metric("Solo", 1, [9])
        raise AssertionError("a one-point series must fail")
    except MetricError as exc:
        assert "two" in str(exc)
