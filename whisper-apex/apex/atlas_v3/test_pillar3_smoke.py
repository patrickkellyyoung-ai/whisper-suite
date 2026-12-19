"""Tests for apex/atlas_v3/pillar3_smoke.py (APEX2-090-R2).

Run:  python -I apex\\atlas_v3\\test_pillar3_smoke.py   (prints APEX2-090-R2 PASS)
"""

from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.atlas_v3 import fallback_router as fr  # noqa: E402
from apex.atlas_v3 import pillar3_smoke as p3  # noqa: E402
from apex.atlas_v3.ui_vram_bar import GaugeError  # noqa: E402


def _nvsmi(line):
    return lambda argv: line


class HotSwapTests(unittest.TestCase):
    def test_hung_atlas_is_swapped_for_ollama(self):
        release = threading.Event()

        def hung(prompt):
            release.wait(1.0)
            return "late"

        try:
            res = p3.run_turn("hi", hung, lambda p: "one two three")
        finally:
            release.set()
        self.assertEqual(res["served_by"], fr.TIER_OLLAMA)
        self.assertEqual(res["attempts"][0], (fr.TIER_ATLAS, fr.OUTCOME_TIMEOUT))
        self.assertEqual(res["attempts"][1], (fr.TIER_OLLAMA, fr.OUTCOME_OK))

    def test_errored_atlas_is_swapped_and_error_is_not_streamed(self):
        def broken(prompt):
            raise RuntimeError("cuda error")

        res = p3.run_turn("hi", broken, lambda p: "alpha beta")
        self.assertEqual(res["served_by"], fr.TIER_OLLAMA)
        self.assertEqual(res["attempts"][0], (fr.TIER_ATLAS, fr.OUTCOME_ERROR))
        self.assertEqual(res["words"], 2)

    def test_healthy_atlas_serves_without_swap(self):
        res = p3.run_turn("hi", lambda p: "fast", lambda p: "never")
        self.assertEqual(res["served_by"], fr.TIER_ATLAS)
        self.assertEqual(len(res["attempts"]), 1)


class StreamingMetricsTests(unittest.TestCase):
    def test_every_streamed_word_is_counted_once(self):
        text = "one two three four five"
        res = p3.run_turn("hi", lambda p: text, lambda p: "x")
        self.assertEqual(res["words"], 5)
        self.assertEqual(res["tokens"], 5)

    def test_sparkline_reflects_streaming_window(self):
        res = p3.run_turn("hi", lambda p: "a b c d", lambda p: "x")
        self.assertTrue(res["sparkline"])
        self.assertEqual(len(res["sparkline"]), 8)  # window_s=8, bucket_s=1

    def test_streaming_is_deterministic_for_same_input(self):
        a = p3.run_turn("hi", lambda p: "a b c", lambda p: "x")
        b = p3.run_turn("hi", lambda p: "a b c", lambda p: "x")
        self.assertEqual(a["sparkline"], b["sparkline"])
        self.assertEqual(a["tokens"], b["tokens"])

    def test_empty_reply_streams_no_tokens(self):
        res = p3.run_turn("hi", lambda p: "   ", lambda p: "x")
        self.assertEqual(res["words"], 0)
        self.assertEqual(res["tokens"], 0)


class GpuGaugeTests(unittest.TestCase):
    def test_gpu_line_uses_injected_nvsmi_output(self):
        res = p3.run_turn("hi", lambda p: "a", lambda p: "b",
                          nvsmi_runner=_nvsmi("0, RTX, 6144, 8192, 66, 91\n"))
        self.assertEqual(res["gpu_bar"], "GPU0 VRAM 75% 66C")

    def test_critical_gpu_is_flagged_in_turn_report(self):
        res = p3.run_turn("hi", lambda p: "a", lambda p: "b",
                          nvsmi_runner=_nvsmi("0, RTX, 8000, 8192, 60, 5\n"))
        self.assertTrue(res["gpu_bar"].endswith("!"))

    def test_missing_nvidia_smi_reports_unavailable_without_failing_turn(self):
        def missing(argv):
            raise GaugeError("nvidia-smi is not installed")

        res = p3.run_turn("hi", lambda p: "a", lambda p: "b", nvsmi_runner=missing)
        self.assertEqual(res["served_by"], fr.TIER_ATLAS)
        self.assertIn("unavailable", res["gpu_bar"])


class OutageTests(unittest.TestCase):
    def test_total_outage_reports_error_and_skipped_cloud(self):
        def broken(prompt):
            raise RuntimeError("device lost")

        res = p3.run_turn("hi", broken, broken)
        self.assertIsNone(res["served_by"])
        self.assertEqual(res["error"], fr.ERR_ALL_FAILED)
        self.assertEqual(res["attempts"][-1], (fr.TIER_CLOUD, fr.OUTCOME_SKIPPED))
        self.assertEqual(res["tokens"], 0)
        self.assertEqual(res["sparkline"], "")


class FullSmokeTests(unittest.TestCase):
    def test_run_smoke_covers_all_three_scenarios(self):
        report = p3.run_smoke()
        self.assertEqual(set(report), {"hot_swap", "healthy", "total_outage"})
        self.assertEqual(report["hot_swap"]["served_by"], fr.TIER_OLLAMA)
        self.assertEqual(report["healthy"]["served_by"], fr.TIER_ATLAS)
        self.assertIsNone(report["total_outage"]["served_by"])

    def test_main_self_check_passes(self):
        self.assertEqual(p3.main(), 0)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("APEX2-090-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
