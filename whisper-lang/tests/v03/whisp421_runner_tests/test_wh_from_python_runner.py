"""unittest adapter for WHISP-421 call-through regression tests."""
import subprocess
import sys
import unittest
from pathlib import Path


TARGET = Path(__file__).resolve().parents[1] / "test_whisp_421_wh_from_py.py"


class WhFromPythonRunnerTest(unittest.TestCase):
    def test_python_to_whisper_calls(self):
        result = subprocess.run([sys.executable, str(TARGET)], cwd=TARGET.parent,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
        self.assertIn("WHISP421_WH_FROM_PY_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
