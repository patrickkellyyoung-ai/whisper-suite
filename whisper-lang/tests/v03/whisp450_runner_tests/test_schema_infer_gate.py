"""Runner unit adapter for the WHISP-450 real acceptance suite."""
import subprocess
import sys
import unittest
from pathlib import Path


class SchemaInferGateTests(unittest.TestCase):
    def test_schema_infer_acceptance_suite_passes(self):
        project = Path(__file__).resolve().parents[3]
        target = project / "tests" / "v03" / "test_whisp_450_schema_infer.py"
        run = subprocess.run(
            [sys.executable, str(target)], cwd=project, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90,
        )
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertIn("WHISP_450_SCHEMA_INFER_PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
