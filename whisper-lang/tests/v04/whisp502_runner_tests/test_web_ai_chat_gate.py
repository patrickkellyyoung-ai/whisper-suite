"""Runner unit adapter for WHISP-502's full-runtime demo tests."""
import subprocess
import sys
import unittest
from pathlib import Path


class WebAIChatGateTests(unittest.TestCase):
    def test_web_ai_chat_acceptance_suite(self):
        project = Path(__file__).resolve().parents[3]
        target = project / "tests" / "v04" / "test_whisp_502_web_ai_chat.py"
        run = subprocess.run(
            [sys.executable, str(target)], cwd=project, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90,
        )
        self.assertEqual(run.returncode, 0, run.stdout)
        self.assertIn("WHISP_502_WEB_AI_CHAT_TESTS_PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
