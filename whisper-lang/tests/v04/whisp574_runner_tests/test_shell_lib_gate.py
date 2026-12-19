"""Runner unit adapter for WHISP-574 safe shell acceptance tests."""
import subprocess
import sys
import unittest
from pathlib import Path


class ShellLibGateTests(unittest.TestCase):
    def test_shell_lib_acceptance_suite(self):
        project = Path(__file__).resolve().parents[3]
        target = project / "tests" / "v04" / "test_whisp_574_shell_lib.py"
        run = subprocess.run(
            [sys.executable, str(target)], cwd=project, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90,
        )
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertIn("WHISP_574_SHELL_LIB_TESTS_PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
