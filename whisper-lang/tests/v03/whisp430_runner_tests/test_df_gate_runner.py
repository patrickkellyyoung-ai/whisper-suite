"""unittest adapter for the WHISP-430 pytest and Whisper import gate."""
import subprocess
import sys
import unittest
from pathlib import Path


TARGET = Path(__file__).resolve().parents[1] / "test_whisp_430_df.py"


class DataFrameGateRunnerTest(unittest.TestCase):
    def test_dataframe_gate(self):
        result = subprocess.run([sys.executable, str(TARGET)], cwd=TARGET.parent,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
        self.assertIn("WHISP430_DATAFRAME_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
