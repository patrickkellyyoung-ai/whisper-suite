"""unittest adapter for the WHISP-395 semantic round-trip corpus."""
import subprocess
import sys
import unittest
from pathlib import Path


TARGET = Path(__file__).resolve().parents[1] / "test_whisp_395_py_to_wh.py"


class RoundTripGateRunnerTest(unittest.TestCase):
    def test_round_trip_corpus(self):
        result = subprocess.run([sys.executable, str(TARGET)], cwd=TARGET.parent,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
        self.assertIn("WHISP395_TRANSLATOR_ROUNDTRIP_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
