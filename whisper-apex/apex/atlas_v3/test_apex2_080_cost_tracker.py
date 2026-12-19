"""Verify APEX cost estimates using provider responses and the usage CLI."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from apex.atlas_v3 import cost_tracker
from apex.contracts import GenerationResponse
from apex.providers.cost_router import ProviderCost


class CostTrackerTests(unittest.TestCase):
    def setUp(self):
        self.local = ProviderCost("atlas", "demo", is_local=True, compute_hourly_rate=3.60, tokens_per_second=100)
        self.cloud = ProviderCost("remote", "demo", input_per_million=2, output_per_million=8)

    def test_cost_and_latency_are_measured_by_route_not_model_name(self):
        tracker = cost_tracker.CostTracker([self.local, self.cloud])
        for latency in (1000, 3000):
            tracker.record(GenerationResponse("private", "demo", "atlas", prompt_tokens=700,
                                              completion_tokens=100, latency_ms=latency))
        tracker.record(GenerationResponse("private", "demo", "remote", prompt_tokens=800,
                                          completion_tokens=200, latency_ms=500))
        report = tracker.comparison()
        self.assertAlmostEqual(report["local"]["estimated_cost"], 0.004)
        self.assertAlmostEqual(report["cloud"]["estimated_cost"], 0.0032)
        self.assertEqual(report["local"]["median_latency_ms"], 2000)
        self.assertEqual(report["local"]["p95_latency_ms"], 3000)
        self.assertEqual(report["cloud"]["completion_tokens"], 200)
        self.assertEqual([row["provider"] for row in report["routes"]], ["atlas", "remote"])
        self.assertNotIn("private", json.dumps(report))

    def test_rolling_window_and_invalid_responses_are_not_counted(self):
        tracker = cost_tracker.CostTracker([self.local, self.cloud], capacity=2)
        for latency in (1, 100, 200):
            tracker.record(GenerationResponse("", "demo", "atlas", latency_ms=latency))
        for response in (
            GenerationResponse("", "wrong-model", "atlas"),
            GenerationResponse("", "demo", "atlas", latency_ms=float("nan")),
            GenerationResponse("", "demo", "atlas", prompt_tokens=-1),
            GenerationResponse("", "demo", "remote", completion_tokens=True),
        ):
            with self.assertRaises(ValueError):
                tracker.record(response)
        report = tracker.comparison()
        self.assertEqual(report["local"]["requests"], 2)
        self.assertEqual(report["local"]["median_latency_ms"], 150)
        self.assertEqual(report["cloud"]["requests"], 0)
        self.assertIsNone(report["cloud"]["p95_latency_ms"])

    def test_cli_reads_usage_and_reports_line_number_for_bad_row(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            prices, usage = base / "prices.json", base / "usage.jsonl"
            prices.write_text(json.dumps([{"provider": "remote", "model": "demo", "output_per_million": 2}]))
            usage.write_text(json.dumps({"provider": "remote", "model": "demo", "prompt_tokens": 0,
                                         "completion_tokens": 300, "latency_ms": 31}) + "\n")
            command = [sys.executable, cost_tracker.__file__, "--prices", str(prices), "--usage", str(usage)]
            good = subprocess.run(command, capture_output=True, text=True, timeout=10)
            self.assertEqual(good.returncode, 0, good.stderr)
            cloud = json.loads(good.stdout)["cloud"]
            self.assertAlmostEqual(cloud["estimated_cost"], 0.0006)
            self.assertEqual(cloud["median_latency_ms"], 31)

            with usage.open("a") as stream:
                stream.write('{"provider":"remote","model":"demo"}\n')
            bad = subprocess.run(command, capture_output=True, text=True, timeout=10)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("usage.jsonl:2:", bad.stderr)
            self.assertFalse(bad.stdout)
