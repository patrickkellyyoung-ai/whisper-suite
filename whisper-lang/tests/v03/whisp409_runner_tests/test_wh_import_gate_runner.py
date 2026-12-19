"""unittest adapter for the WHISP-409 Python import integration gate."""
import subprocess
import sys
import unittest
from pathlib import Path


TARGET = Path(__file__).resolve().parents[1] / "test_whisp_409_wh_from_py.py"


class WhisperImportGateRunnerTest(unittest.TestCase):
    def test_whisper_import_gate(self):
        result = subprocess.run([sys.executable, str(TARGET)], cwd=TARGET.parent,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
        self.assertIn("WHISP409_PY_IMPORT_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
