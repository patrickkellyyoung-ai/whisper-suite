"""Runner unit adapter for WHISP-531's full-runtime game test."""
import subprocess
import sys
import unittest
from pathlib import Path


class CanvasBouncerGateTests(unittest.TestCase):
    def test_canvas_bouncer_acceptance_suite(self):
        project = Path(__file__).resolve().parents[3]
        target = project / "tests" / "v04" / "test_whisp_531_canvas_bouncer.py"
        run = subprocess.run(
            [sys.executable, str(target)], cwd=project, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90,
        )
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertIn("WHISP_531_CANVAS_BOUNCER_TESTS_PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
