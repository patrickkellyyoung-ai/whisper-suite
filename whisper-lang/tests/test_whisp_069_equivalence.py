"""WHISP-069: Interpreter vs Native Executable equivalence suite.

Acceptance Test: pytest tests/test_whisp_069_equivalence.py proves 100% output equivalence.
"""

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROGRAMS = [
    "let x = 2\nlet y = x * 3\n",
    "fn add(a: Int, b: Int) -> Int:\n    return a + b\nlet z = add(2, 3)\n",
    "let total = 0\nfor i in 1..5:\n    total += i\n",
]


class TestEquivalence(unittest.TestCase):
    def test_equivalence(self):
        for idx, src in enumerate(PROGRAMS):
            with self.subTest(program=idx):
                run_res = subprocess.run(
                    [sys.executable, "-m", "whisper_lang", "run", "-"],
                    input=src,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                build_res = subprocess.run(
                    [sys.executable, "-m", "whisper_lang", "build", "-"],
                    input=src,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(run_res.returncode, build_res.returncode,
                                 f"exit mismatch: {run_res.returncode} vs {build_res.returncode}")
                self.assertEqual(run_res.stdout, build_res.stdout,
                                 f"stdout mismatch: {run_res.stdout!r} vs {build_res.stdout!r}")


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestEquivalence)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print("WHISP_069_EQUIVALENCE_PASS")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
