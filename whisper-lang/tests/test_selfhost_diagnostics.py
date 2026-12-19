"""Tests for WHISP2-051-R2 self-hosted diagnostic formatter in .wh."""
import os
import re
import sys
import unittest

DIAG_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "whisper_lang", "selfhost", "diagnostics.wh")
)


class TestSelfhostDiagnosticsWh(unittest.TestCase):
    def test_file_exists_and_has_symbols(self) -> None:
        self.assertTrue(os.path.isfile(DIAG_PATH), "diagnostics.wh must exist")
        with open(DIAG_PATH, "r", encoding="utf-8") as f:
            src = f.read()

        self.assertGreater(len(src), 500)
        self.assertIn("struct Diagnostic", src)
        for fn_name in ("severity_color", "reset_color", "repeat_char", "format_caret_line", "format_diagnostic", "format_all"):
            self.assertRegex(src, rf"\bfn\s+{fn_name}\s*\(")

        # Balanced braces
        self.assertEqual(src.count("{"), src.count("}"), "Unbalanced braces in diagnostics.wh")
        # ANSI color codes present
        self.assertIn("\\x1b[31;1m", src)
        self.assertIn("\\x1b[0m", src)


if __name__ == "__main__":
    res = unittest.main(exit=False)
    if res.result.wasSuccessful():
        print("PASS: WHISP2-051-R2 diagnostics.wh self-hosted formatter tests passed.")
    else:
        sys.exit(1)
