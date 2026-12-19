from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.native.cutover.vram_comparison import build_report, compare_bytes, collect_gpu_processes, parse_process_rows


class VramComparisonTests(unittest.TestCase):
    def test_process_parser_handles_multiple_rows_and_permission_denial(self):
        rows = parse_process_rows("11520, C:\\Apps\\llama-server.exe, 1024\n2228, [Insufficient Permissions], [N/A]\ninvalid,row")
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0]["is_legacy"])
        self.assertEqual(rows[0]["memory_mb"], 1024.0)
        self.assertFalse(rows[1]["memory_available"])

    def test_comparison_math_and_missing_measurements(self):
        report = compare_bytes(900, 1200)
        self.assertTrue(report["available"])
        self.assertEqual(report["delta_bytes"], -300)
        self.assertEqual(report["delta_percent_vs_legacy"], -25.0)
        self.assertEqual(report["lower_footprint"], "native")
        self.assertFalse(compare_bytes(100, None)["available"])
        with self.assertRaises(ValueError):
            compare_bytes(-1, 5)

    def test_nvidia_smi_collection_reports_failure_without_fabricating_rows(self):
        with patch("atlas.native.cutover.vram_comparison.shutil.which", return_value=None):
            result = collect_gpu_processes()
        self.assertFalse(result["available"])
        self.assertEqual(result["processes"], [])

    def test_report_keeps_inaccessible_legacy_measurement_unavailable(self):
        process_table = {"available": True, "processes": [
            {"pid": 1, "process": "python.exe", "memory_mb": None, "memory_available": False, "is_legacy": False},
            {"pid": 2, "process": "llama-server.exe", "memory_mb": None, "memory_available": False, "is_legacy": True}],
            "legacy_processes": [{"pid": 2, "process": "llama-server.exe", "memory_mb": None,
                                  "memory_available": False, "is_legacy": True}]}
        native = {"available": True, "pid": 1, "allocator_delta_bytes": 4096, "verified": True}
        report = build_report(process_table, native)
        self.assertFalse(report["comparison"]["available"])
        self.assertIsNone(report["legacy"]["gpu_process_memory_bytes"])
        self.assertFalse(report["legacy"]["runtime_started_by_report"])


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(VramComparisonTests))
    print("ATLAS3-193-R2_OK")
    if not result.wasSuccessful():
        raise SystemExit(1)
