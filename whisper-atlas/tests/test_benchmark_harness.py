"""ATLAS-285 acceptance tests for the reproducible benchmark harness.

Every assertion is on a measured value or a real artifact written to a temp
directory. The harness is executed end-to-end through its CLI so the PASS
token and exit status are proven, not assumed.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.harness import (  # noqa: E402
    NumpyMatmulBackend,
    PASS_TOKEN,
    REQUIRED_FIELDS,
    SCHEMA,
    _default_prompt,
    build_report,
    collect_hardware,
    git_provenance,
    run_benchmark,
)

HARNESS = ROOT / "benchmarks" / "harness.py"


class HardwareAndProvenanceTests(unittest.TestCase):
    def test_hardware_has_real_values(self):
        hw = collect_hardware()
        self.assertIsInstance(hw["os"], str)
        self.assertTrue(hw["os"])
        self.assertIsInstance(hw["python"], str)
        self.assertIn("gpus", hw)
        self.assertIsInstance(hw["gpus"], list)
        # psutil is a hard dependency of this environment; RAM must be real.
        self.assertIsNotNone(hw["total_ram_mb"])
        self.assertGreater(hw["total_ram_mb"], 0)
        self.assertIsNotNone(hw["cpu_logical"])
        self.assertGreaterEqual(hw["cpu_logical"], 1)

    def test_git_provenance_shape(self):
        prov = git_provenance(ROOT)
        self.assertIn("git_sha", prov)
        self.assertIn("git_dirty", prov)
        if prov["git_sha"] is not None:
            self.assertRegex(prov["git_sha"], r"^[0-9a-f]{7,40}$")
            self.assertIsInstance(prov["git_dirty"], bool)

    def test_prompt_is_deterministic(self):
        self.assertEqual(_default_prompt(32, 97), _default_prompt(32, 97))
        self.assertEqual(len(_default_prompt(32, 97)), 32)
        self.assertTrue(all(0 <= t < 97 for t in _default_prompt(32, 97)))


class BenchmarkRunTests(unittest.TestCase):
    def make(self, max_new_tokens=8):
        return run_benchmark(
            lambda: NumpyMatmulBackend(vocab=128, hidden=64),
            prompt_tokens=_default_prompt(24, 128),
            max_new_tokens=max_new_tokens,
            model="synthetic:test",
        )

    def test_required_fields_present_and_measured(self):
        result = self.make().as_dict()
        for field in REQUIRED_FIELDS:
            self.assertIn(field, result)
        self.assertEqual(result["schema"], SCHEMA)
        self.assertGreaterEqual(result["load_ms"], 0.0)
        self.assertGreater(result["ttft_ms"], 0.0)
        self.assertGreater(result["prefill_tps"], 0.0)
        self.assertGreater(result["decode_tps"], 0.0)
        self.assertGreater(result["peak_ram_mb"], 0.0)
        self.assertEqual(result["prompt_tokens"], 24)
        self.assertEqual(result["generated_tokens"], 8)

    def test_single_token_run_reports_null_decode_tps(self):
        result = self.make(max_new_tokens=1).as_dict()
        self.assertIsNone(result["decode_tps"])
        self.assertGreater(result["ttft_ms"], 0.0)

    def test_longer_generation_does_more_work(self):
        # Real work: 40 decode steps must take more decode time than 4 steps.
        short = self.make(max_new_tokens=4).as_dict()
        long = self.make(max_new_tokens=40).as_dict()
        self.assertEqual(short["generated_tokens"], 4)
        self.assertEqual(long["generated_tokens"], 40)
        self.assertGreater(long["decode_ms"], short["decode_ms"])

    def test_backend_name_and_model_recorded(self):
        result = self.make().as_dict()
        self.assertEqual(result["backend"], "synthetic:numpy-matmul")
        self.assertEqual(result["model"], "synthetic:test")

    def test_empty_prompt_rejected(self):
        with self.assertRaises(ValueError):
            run_benchmark(lambda: NumpyMatmulBackend(vocab=8, hidden=8),
                          prompt_tokens=[], max_new_tokens=2)

    def test_report_contains_markdown_table(self):
        report = build_report([self.make()])
        self.assertEqual(len(report["runs"]), 1)
        md = report["markdown"]
        self.assertIn("| Run | Model | Backend | Load ms | TTFT ms |", md)
        self.assertIn("synthetic:test", md)
        self.assertIn("synthetic:numpy-matmul", md)
        self.assertIn("Peak VRAM MB", md)


class CliEndToEndTests(unittest.TestCase):
    def test_cli_writes_json_and_markdown_and_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "bench.json"
            md_path = Path(tmp) / "bench.md"
            proc = subprocess.run(
                [sys.executable, str(HARNESS), "--repeat", "2",
                 "--prompt-tokens", "16", "--max-new-tokens", "4",
                 "--json", str(json_path), "--markdown", str(md_path)],
                capture_output=True, text=True, cwd=str(ROOT), timeout=180,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn(PASS_TOKEN, proc.stdout)
            self.assertTrue(json_path.is_file())
            self.assertTrue(md_path.is_file())

            report = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(report["schema"], SCHEMA)
            self.assertEqual(len(report["runs"]), 2)
            for run in report["runs"]:
                for field in REQUIRED_FIELDS:
                    self.assertIn(field, run)
                self.assertGreater(run["prefill_tps"], 0.0)
                self.assertGreater(run["peak_ram_mb"], 0.0)
            self.assertIn("| Run |", md_path.read_text(encoding="utf-8"))

    def test_cli_rejects_bad_repeat(self):
        proc = subprocess.run(
            [sys.executable, str(HARNESS), "--repeat", "0"],
            capture_output=True, text=True, cwd=str(ROOT), timeout=60,
        )
        self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
