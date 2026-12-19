"""Runner adapter for WHISP-482 API routing acceptance tests."""
import subprocess
import sys
import unittest
from pathlib import Path


class APIRoutesGateTests(unittest.TestCase):
    def test_api_routes_acceptance_suite(self):
        project = Path(__file__).resolve().parents[3]
        target = project / "tests" / "v04" / "test_whisp_482_api_routes.py"
        run = subprocess.run(
            [sys.executable, str(target)], cwd=project, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90,
        )
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertIn("WHISP_482_API_ROUTES_PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
