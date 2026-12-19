"""Runner unit adapter for WHISP-559 calculator interaction tests."""
import subprocess
import sys
import unittest
from pathlib import Path


class GUICalculatorGateTests(unittest.TestCase):
    def test_gui_calculator_acceptance_suite(self):
        project = Path(__file__).resolve().parents[3]
        target = project / "tests" / "v04" / "test_whisp_559_gui_calculator.py"
        run = subprocess.run(
            [sys.executable, str(target)], cwd=project, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90,
        )
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertIn("WHISP_559_GUI_CALCULATOR_TESTS_PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
