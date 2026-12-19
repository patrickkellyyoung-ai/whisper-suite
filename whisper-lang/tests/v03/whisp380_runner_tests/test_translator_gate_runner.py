"""unittest adapter for the WHISP-380 pytest/CLI translation gate."""
import subprocess
import sys
import unittest
from pathlib import Path


TARGET = Path(__file__).resolve().parents[1] / "test_whisp_380_translate.py"


class TranslatorGateRunnerTest(unittest.TestCase):
    def test_python_translation_gate(self):
        result = subprocess.run([sys.executable, str(TARGET)], cwd=TARGET.parent,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
        self.assertIn("WHISP380_PYTHON_TRANSLATOR_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
