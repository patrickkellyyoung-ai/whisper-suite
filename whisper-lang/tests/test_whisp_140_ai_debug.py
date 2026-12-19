"""Tests for WHISP-140 (ide/js/ai_debug.js)."""

import subprocess
import sys

NODE_SCRIPT = r"""
import { suggestFixForDiagnostic, generateWhisperTestSnippet, renderAiDebugPanelHTML } from "file:///C:/Users/Kelly/Desktop/Projects/whisper_lang/ide/js/ai_debug.js";
import assert from "node:assert/strict";

const fix = suggestFixForDiagnostic({ code: "E0382", message: "use of moved value" });
assert.equal(fix.title, "Avoid use-after-move");

const testCode = generateWhisperTestSnippet("add", ["a", "b"]);
assert.ok(testCode.includes("fn test_add():"));
assert.ok(testCode.includes("add(1, 2)"));

const html = renderAiDebugPanelHTML([{ code: "E0308", message: "type mismatch" }]);
assert.ok(html.includes("Fix type mismatch"));
console.log("WHISP-140 PASS: ai_debug.js fix suggestions and test generation verified");
"""


def test_ai_debug() -> None:
    res = subprocess.run(
        ["node", "--input-type=module", "-e", NODE_SCRIPT],
        capture_output=True,
        text=True,
    )
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    assert res.returncode == 0


if __name__ == "__main__":
    test_ai_debug()
