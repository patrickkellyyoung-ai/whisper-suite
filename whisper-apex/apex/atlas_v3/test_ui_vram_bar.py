"""Tests for apex/atlas_v3/ui_vram_bar.py (APEX2-068-R2).

Run:  python -I apex\\atlas_v3\\test_ui_vram_bar.py   (prints APEX2-068-R2 PASS)
"""

from __future__ import annotations

import shutil
import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.atlas_v3 import ui_vram_bar as bar  # noqa: E402


def _stat(used, total, temp, idx=0, name="RTX 3050"):
    return bar.GpuStat(index=idx, name=name, mem_used_mib=used, mem_total_mib=total,
                       temp_c=temp, util_pct=10)


class ParsingTests(unittest.TestCase):
    def test_parses_real_csv_layout(self):
        text = "0, NVIDIA GeForce RTX 3050, 7000, 8192, 61, 12\n"
        (s,) = bar.parse_nvidia_smi_csv(text)
        self.assertEqual(s.index, 0)
        self.assertEqual(s.name, "NVIDIA GeForce RTX 3050")
        self.assertEqual(s.mem_used_mib, 7000.0)
        self.assertEqual(s.mem_total_mib, 8192.0)
        self.assertEqual(s.temp_c, 61)
        self.assertEqual(s.util_pct, 12)

    def test_multiple_gpus_in_order(self):
        text = "0, A, 1, 10, 40, 0\n1, B, 2, 20, 50, 5\n"
        stats = bar.parse_nvidia_smi_csv(text)
        self.assertEqual([s.index for s in stats], [0, 1])

    def test_not_available_fields_become_none_not_zero(self):
        (s,) = bar.parse_nvidia_smi_csv("0, X, [N/A], 8192, [Not Supported], [N/A]\n")
        self.assertIsNone(s.mem_used_mib)
        self.assertIsNone(s.temp_c)
        self.assertIsNone(s.util_pct)
        self.assertEqual(s.mem_total_mib, 8192.0)

    def test_wrong_field_count_rejected(self):
        with self.assertRaises(bar.GaugeError):
            bar.parse_nvidia_smi_csv("0, X, 1, 2\n")

    def test_non_numeric_field_rejected(self):
        with self.assertRaises(bar.GaugeError):
            bar.parse_nvidia_smi_csv("0, X, lots, 8192, 50, 1\n")

    def test_missing_index_rejected(self):
        with self.assertRaises(bar.GaugeError):
            bar.parse_nvidia_smi_csv("[N/A], X, 1, 2, 3, 4\n")

    def test_blank_lines_skipped(self):
        self.assertEqual(bar.parse_nvidia_smi_csv("\n\n"), [])


class GaugeBandTests(unittest.TestCase):
    def test_vram_fraction_and_bands(self):
        self.assertEqual(bar.gauge_for(_stat(1000, 8000, 40)).vram_band, "ok")
        self.assertEqual(bar.gauge_for(_stat(6000, 8000, 40)).vram_band, "warn")   # 75%
        self.assertEqual(bar.gauge_for(_stat(7200, 8000, 40)).vram_band, "critical")  # 90%
        self.assertAlmostEqual(bar.gauge_for(_stat(4000, 8000, 40)).vram_fraction, 0.5)

    def test_vram_boundary_just_below_warn_is_ok(self):
        self.assertEqual(bar.gauge_for(_stat(5999, 8000, 40)).vram_band, "ok")

    def test_temperature_bands_with_boundaries(self):
        self.assertEqual(bar.gauge_for(_stat(1, 8, 69)).temp_band, "ok")
        self.assertEqual(bar.gauge_for(_stat(1, 8, 70)).temp_band, "warm")
        self.assertEqual(bar.gauge_for(_stat(1, 8, 84)).temp_band, "warm")
        self.assertEqual(bar.gauge_for(_stat(1, 8, 85)).temp_band, "hot")

    def test_unknown_when_data_missing(self):
        g = bar.gauge_for(bar.GpuStat(0, "X", None, None, None, None))
        self.assertEqual((g.vram_band, g.temp_band), ("unknown", "unknown"))
        self.assertIsNone(g.vram_fraction)

    def test_zero_total_memory_is_unknown_not_divide_by_zero(self):
        g = bar.gauge_for(_stat(5, 0, 40))
        self.assertIsNone(g.vram_fraction)
        self.assertEqual(g.vram_band, "unknown")

    def test_used_above_total_is_clamped(self):
        self.assertEqual(bar.gauge_for(_stat(9000, 8000, 40)).vram_fraction, 1.0)


class RenderTests(unittest.TestCase):
    def test_top_bar_text_for_one_gpu(self):
        states = [bar.gauge_for(_stat(7000, 8000, 61))]
        self.assertEqual(bar.render_top_bar(states), "GPU0 VRAM 88% 61C")

    def test_critical_or_hot_gets_warning_flag(self):
        hot = bar.render_top_bar([bar.gauge_for(_stat(1000, 8000, 90))])
        crit = bar.render_top_bar([bar.gauge_for(_stat(7900, 8000, 40))])
        calm = bar.render_top_bar([bar.gauge_for(_stat(1000, 8000, 40))])
        self.assertTrue(hot.endswith("!"))
        self.assertTrue(crit.endswith("!"))
        self.assertFalse(calm.endswith("!"))

    def test_unknown_values_render_placeholders(self):
        text = bar.render_top_bar([bar.gauge_for(bar.GpuStat(0, "X", None, None, None, None))])
        self.assertEqual(text, "GPU0 VRAM ? --C")

    def test_no_gpus_message(self):
        self.assertEqual(bar.render_top_bar([]), "GPU: none detected")

    def test_multiple_gpus_joined(self):
        states = [bar.gauge_for(_stat(1000, 8000, 40, idx=0)),
                  bar.gauge_for(_stat(4000, 8000, 50, idx=1))]
        self.assertEqual(bar.render_top_bar(states), "GPU0 VRAM 12% 40C | GPU1 VRAM 50% 50C")


class RunnerTests(unittest.TestCase):
    def test_query_builds_expected_argv(self):
        seen = []

        def fake(argv):
            seen.append(argv)
            return "0, X, 1, 8, 40, 0\n"

        stats = bar.query_nvidia_smi(fake)
        self.assertEqual(seen[0][0], "nvidia-smi")
        self.assertIn("--format=csv,noheader,nounits", seen[0])
        self.assertEqual(stats[0].index, 0)

    def test_bar_text_reports_failure_instead_of_raising(self):
        def failing(argv):
            raise bar.GaugeError("nvidia-smi failed (9): driver not loaded")

        self.assertIn("unavailable", bar.bar_text(failing))

    def test_bar_text_end_to_end_with_fake_output(self):
        self.assertEqual(
            bar.bar_text(lambda argv: "0, RTX, 2048, 8192, 55, 3\n"),
            "GPU0 VRAM 25% 55C",
        )

    @unittest.skipUnless(shutil.which("nvidia-smi"), "nvidia-smi not on PATH")
    def test_live_nvidia_smi_when_present(self):
        stats = bar.query_nvidia_smi()
        self.assertGreaterEqual(len(stats), 1)
        self.assertIsNotNone(stats[0].mem_total_mib)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("APEX2-068-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
