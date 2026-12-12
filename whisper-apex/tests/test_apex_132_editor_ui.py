"""Tests for APEX-132 (ui/js/editor.js)."""

import subprocess
import sys

NODE_SCRIPT = r"""
import { highlightCode, renderCodeEditorHTML } from "file:///C:/Users/Kelly/Desktop/Projects/whisper_apex/ui/js/editor.js";
import assert from "node:assert/strict";

const sample = 'def greet(name):\n    # say hi\n    return "hello " + name\n';
const hl = highlightCode(sample, "python");
assert.ok(hl.includes('<span class="tok-keyword">def</span>'));
assert.ok(hl.includes('<span class="tok-comment"># say hi</span>'));
assert.ok(hl.includes('<span class="tok-string">"hello "</span>'));

const html = renderCodeEditorHTML({ filename: "app.py", code: sample, language: "python" });
assert.ok(html.includes("app.py"));
assert.ok(html.includes('<span class="line-no">1</span>'));
console.log("APEX-132 PASS: editor.js syntax highlighting and line-numbered rendering verified");
"""


def test_editor_ui() -> None:
    res = subprocess.run(
        ["node", "--input-type=module", "-e", NODE_SCRIPT],
        capture_output=True,
        text=True,
    )
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    assert res.returncode == 0


if __name__ == "__main__":
    test_editor_ui()
