"""Runner unit adapter for WHISP-562 system monitor acceptance tests."""
import subprocess
import sys
import unittest
from pathlib import Path


class GUISysmonGateTests(unittest.TestCase):
    def test_gui_sysmon_acceptance_suite(self):
        project = Path(__file__).resolve().parents[3]
        target = project / "tests" / "v04" / "test_whisp_562_gui_sysmon.py"
        run = subprocess.run(
            [sys.executable, str(target)], cwd=project, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90,
        )
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertIn("WHISP_562_GUI_SYSMON_TESTS_PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
