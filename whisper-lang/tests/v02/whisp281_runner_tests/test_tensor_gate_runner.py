"""unittest adapter for the WHISP-281 native Rust-kernel gate."""
import subprocess
import sys
import unittest
from pathlib import Path


TARGET = Path(__file__).resolve().parents[1] / "test_whisp_281_tensor_ops.py"


class TensorGateRunnerTest(unittest.TestCase):
    def test_tensor_kernel_gate(self):
        result = subprocess.run([sys.executable, str(TARGET)], cwd=TARGET.parent,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + "\n" + result.stderr)
        self.assertIn("WHISP281_TENSOR_KERNELS_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
