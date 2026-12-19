"""unittest adapter for the WHISP-419 stdlib compatibility matrix."""
import subprocess
import sys
import unittest
from pathlib import Path


TARGET = Path(__file__).resolve().parents[1] / "test_whisp_419_py_stdlib20.py"


class Stdlib20GateRunnerTest(unittest.TestCase):
    def test_twenty_real_modules(self):
        result = subprocess.run([sys.executable, str(TARGET)], cwd=TARGET.parent,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
        self.assertIn("WHISP419_STDLIB20_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
