"""unittest adapter for the WHISP-282 Rust JSON module test gate."""
import subprocess
import sys
import unittest
from pathlib import Path


TARGET = Path(__file__).resolve().parents[1] / "test_whisp_282_json.py"


class JsonModuleRunnerTest(unittest.TestCase):
    def test_json_gate(self):
        result = subprocess.run([sys.executable, str(TARGET)], cwd=TARGET.parent,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
        self.assertIn("WHISP282_JSON_RFC8259_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
