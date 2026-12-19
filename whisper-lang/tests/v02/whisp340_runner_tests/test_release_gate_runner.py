"""unittest adapter so runner_cli's unit mode can execute the pytest release gate."""
import subprocess
import sys
import unittest
from pathlib import Path


TARGET = Path(__file__).resolve().parents[1] / "test_whisp_340_frenzy1_gate.py"


class ReleaseGateRunnerTest(unittest.TestCase):
    def test_whisp340_gate(self):
        result = subprocess.run(
            [sys.executable, str(TARGET)], cwd=TARGET.parent,
            capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
        self.assertIn("WHISP340_FRENZY1_RELEASE_GATE_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
