from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.native.cutover.console_pro_cutover import NativeConsoleTelemetry


class FakeEngine:
    def info(self):
        return {"selected": "cpu", "device_index": 0,
                "backends": [{"name": "cpu", "available": True, "detail": "reference CPU"}]}


class FakeSelector:
    def __init__(self):
        self.calls = []

    def select(self, preferred=None, verify=True):
        self.calls.append((preferred, verify))
        scores = [SimpleNamespace(backend="cuda", available=False, verified=False,
                                  score=-1.0, probe_ms=None, detail="no CUDA device"),
                  SimpleNamespace(backend="cpu", available=True, verified=True,
                                  score=15.0, probe_ms=0.25, detail="vector add max error=0")]
        return SimpleNamespace(backend="cpu", requested=preferred, engine=FakeEngine(),
                               scores=scores, evidence=["CPU numerical probe passed"])


class NativeTelemetryTests(unittest.TestCase):
    def test_snapshot_reports_real_selector_evidence_json_safely(self):
        selector = FakeSelector()
        telemetry = NativeConsoleTelemetry(selector=selector, clock=iter([10.0, 10.004]).__next__)
        report = telemetry.snapshot()
        self.assertEqual(report["source"], "atlas-pure-silicon")
        self.assertEqual(report["selected"], "cpu")
        self.assertTrue(report["verified"])
        self.assertEqual(report["probe_ms"], 4.0)
        self.assertIsNone(report["backends"][0]["probe_ms"])
        self.assertEqual(selector.calls, [(None, True)])
        self.assertIn("CPU numerical probe passed", report["evidence"])

    def test_merge_preserves_existing_console_fields_and_returns_defensive_cache(self):
        telemetry = NativeConsoleTelemetry(selector=FakeSelector())
        original = {"ok": True, "state": "ONLINE", "total_agents": 3}
        merged = telemetry.merge_status(original, preferred="cpu")
        self.assertEqual(merged["state"], "ONLINE")
        self.assertEqual(merged["native_atlas"]["requested"], "cpu")
        self.assertNotIn("native_atlas", original)
        cached = telemetry.cached_snapshot()
        cached["backends"].clear()
        self.assertEqual(len(telemetry.cached_snapshot()["backends"]), 2)

    def test_invalid_status_is_rejected(self):
        telemetry = NativeConsoleTelemetry(selector=FakeSelector())
        with self.assertRaises(TypeError):
            telemetry.merge_status([], preferred="cpu")


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(NativeTelemetryTests))
    print("ATLAS3-175_OK")
    if not result.wasSuccessful():
        raise SystemExit(1)
