"""Runner unit adapter for WHISP-609 navigation acceptance tests."""
import subprocess
import sys
import unittest
from pathlib import Path


class LspNavGateTests(unittest.TestCase):
    def test_lsp_navigation_acceptance_suite(self):
        project = Path(__file__).resolve().parents[3]
        target = project / "tests" / "v04" / "test_whisp_609_lsp_nav_v2.py"
        run = subprocess.run(
            [sys.executable, str(target)], cwd=project, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90,
        )
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertIn("WHISP_609_LSP_NAV_TESTS_PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
