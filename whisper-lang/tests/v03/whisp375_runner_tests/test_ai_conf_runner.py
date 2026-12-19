"""unittest adapter for the WHISP-375 offline AI conformance suite."""
import subprocess
import sys
import unittest
from pathlib import Path


TARGET = Path(__file__).resolve().parents[1] / "test_whisp_375_ai_conf.py"


class AIConformanceRunnerTest(unittest.TestCase):
    def test_ai_primitives_conformance(self):
        result = subprocess.run([sys.executable, str(TARGET)], cwd=TARGET.parent,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
        self.assertIn("WHISP375_AI_CONFORMANCE_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
