"""Executable behavior and escaping tests for WHISP-485."""
from __future__ import annotations

import sys
import unittest
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.code_widget import code_editor  # noqa: E402


class CodeWidgetTests(unittest.TestCase):
    def test_renders_editor_highlight_and_line_numbers(self):
        html = code_editor("fn go() {\n  let n = 42\n}", widget_id="sample", title="Example")
        self.assertIn('data-wh-widget="code"', html)
        self.assertIn('id="sample-input"', html)
        self.assertIn('<label class="wh-code-title" for="sample-input">Example</label>', html)
        self.assertIn('class="wh-code-keyword">fn</span>', html)
        self.assertIn('class="wh-code-number">42</span>', html)
        self.assertIn('data-for="sample"', html)
        self.assertIn('join("\\n")', html)  # live line-number refresh

    def test_user_source_and_attributes_are_escaped(self):
        source = '</textarea><img src=x onerror="alert(1)">\nlet x = "<script>"'
        html = code_editor(source, widget_id='x"><script>', title="<unsafe>")
        self.assertNotIn('<img src=x', html)
        self.assertNotIn('<script>"', html)
        self.assertIn('&lt;/textarea&gt;&lt;img', html)
        self.assertIn('id="x&quot;&gt;&lt;script&gt;"', html)
        self.assertIn('&lt;unsafe&gt;', html)

    def test_language_and_plain_text_modes(self):
        js = code_editor("const answer = 7", language="javascript")
        self.assertIn('data-language="javascript"', js)
        self.assertIn('class="wh-code-keyword">const</span>', js)
        plain = code_editor("<b>literal</b>", language="text", line_numbers=False)
        self.assertIn('&lt;b&gt;literal&lt;/b&gt;', plain)
        self.assertNotIn('<pre class="wh-code-lines"', plain)
        if shutil.which("node"):
            script = re.search(r"<script>(.*?)</script>", js, re.S).group(1)
            result = subprocess.run([shutil.which("node"), "--check"], input=script,
                                    text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_read_only_and_validation(self):
        read_only = code_editor("fn x() {}", read_only=True)
        self.assertIn(" autocomplete=\"off\" readonly", read_only)
        with self.assertRaises(ValueError):
            code_editor("x", language="unknown")
        with self.assertRaises(ValueError):
            code_editor("x", widget_id=" ")
        with self.assertRaises(TypeError):
            code_editor(42)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CodeWidgetTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    print("WHISP-485 PASS: editor, syntax highlighting, updates, and escaping")
    print("WHISP485_CODE_WIDGET_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
