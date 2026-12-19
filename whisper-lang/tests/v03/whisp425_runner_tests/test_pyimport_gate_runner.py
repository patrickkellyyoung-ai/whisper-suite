"""unittest adapter for the WHISP-425 real-module integration gate."""
import subprocess
import sys
import unittest
from pathlib import Path


TARGET = Path(__file__).resolve().parents[1] / "test_whisp_425_pyimport_gate.py"


class PyImportGateRunnerTest(unittest.TestCase):
    def test_pyimport_v2_gate(self):
        result = subprocess.run([sys.executable, str(TARGET)], cwd=TARGET.parent,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
        self.assertIn("WHISP425_PYIMPORT_V2_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
