"""Tests for apex/atlas_v3/toks_sparkline.py (APEX2-082-R2).

Run:  python -I apex\\atlas_v3\\test_toks_sparkline.py   (prints APEX2-082-R2 PASS)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.atlas_v3 import toks_sparkline as ts  # noqa: E402


class RateSeriesTests(unittest.TestCase):
    def test_tokens_in_same_bucket_are_summed(self):
        s = ts.TokenRateSeries(window_s=3, bucket_s=1)
        s.record(2, at=0.1)
        s.record(3, at=0.9)
        self.assertEqual(s.rates(now=0.5), [0.0, 0.0, 5.0])

    def test_empty_buckets_are_zero_not_missing(self):
        s = ts.TokenRateSeries(window_s=4, bucket_s=1)
        s.record(4, at=0.5)
        self.assertEqual(s.rates(now=3.5), [4.0, 0.0, 0.0, 0.0])

    def test_rate_scales_with_bucket_width(self):
        s = ts.TokenRateSeries(window_s=2, bucket_s=0.5)
        s.record(3, at=0.1)
        rates = s.rates(now=0.2)
        self.assertEqual(rates[-1], 6.0)  # 3 tokens over 0.5 s

    def test_old_buckets_fall_out_of_the_window(self):
        s = ts.TokenRateSeries(window_s=2, bucket_s=1)
        s.record(9, at=0.5)
        self.assertEqual(s.rates(now=5.5), [0.0, 0.0])
        self.assertEqual(s.total_tokens, 9)  # lifetime total is unaffected

    def test_window_is_ordered_oldest_first(self):
        s = ts.TokenRateSeries(window_s=3, bucket_s=1)
        s.record(1, at=0.2)
        s.record(2, at=1.2)
        s.record(3, at=2.2)
        self.assertEqual(s.rates(now=2.9), [1.0, 2.0, 3.0])

    def test_stall_shows_as_zero_at_the_end(self):
        s = ts.TokenRateSeries(window_s=3, bucket_s=1)
        s.record(5, at=0.5)
        s.record(5, at=1.5)
        self.assertEqual(s.rates(now=2.5)[-1], 0.0)

    def test_clock_is_used_when_no_explicit_time(self):
        now = [10.0]
        s = ts.TokenRateSeries(window_s=2, bucket_s=1, clock=lambda: now[0])
        s.record(2)
        now[0] = 11.0
        s.record(4)
        self.assertEqual(s.rates(), [2.0, 4.0])

    def test_timestamps_must_not_go_backwards(self):
        s = ts.TokenRateSeries()
        s.record(1, at=5.0)
        with self.assertRaises(ts.SparklineError):
            s.record(1, at=4.0)

    def test_invalid_configuration_rejected(self):
        for kwargs in ({"window_s": 0}, {"bucket_s": 0}, {"window_s": 0.5, "bucket_s": 1}):
            with self.assertRaises(ts.SparklineError, msg=str(kwargs)):
                ts.TokenRateSeries(**kwargs)

    def test_invalid_counts_rejected(self):
        s = ts.TokenRateSeries()
        for bad in (0, -1, True, 1.5, "2"):
            with self.assertRaises(ts.SparklineError, msg=repr(bad)):
                s.record(bad, at=0.0)


class SparklineRenderTests(unittest.TestCase):
    def test_scaled_to_series_min_and_max(self):
        self.assertEqual(ts.sparkline([0, 7]), "▁█")
        self.assertEqual(ts.sparkline([2, 6, 0, 8]), "▃▆▁█")

    def test_flat_series_renders_lowest_block(self):
        self.assertEqual(ts.sparkline([3.0, 3.0, 3.0]), "▁▁▁")

    def test_empty_series_renders_empty(self):
        self.assertEqual(ts.sparkline([]), "")

    def test_length_matches_input(self):
        self.assertEqual(len(ts.sparkline([1, 2, 3, 4, 5])), 5)


class SvgTests(unittest.TestCase):
    def test_points_span_width_and_invert_y(self):
        pts = ts.svg_polyline([0, 10], width=100, height=50).split(" ")
        self.assertEqual(pts, ["0.0,50.0", "100.0,0.0"])

    def test_flat_series_drawn_on_baseline(self):
        pts = ts.svg_polyline([4, 4, 4], width=20, height=10).split(" ")
        self.assertTrue(all(p.endswith(",10.0") for p in pts))

    def test_single_point_sits_at_origin_column(self):
        self.assertEqual(ts.svg_polyline([5], width=10, height=10), "0.0,10.0")

    def test_empty_and_invalid_dimensions(self):
        self.assertEqual(ts.svg_polyline([]), "")
        with self.assertRaises(ts.SparklineError):
            ts.svg_polyline([1, 2], width=0)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("APEX2-082-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
