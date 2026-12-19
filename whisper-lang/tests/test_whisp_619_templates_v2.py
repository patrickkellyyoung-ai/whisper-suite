"""WHISP-619 acceptance: Whisper IDE v2 project templates wizard (ide/js/templates_v2.js)."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULE = ROOT / "ide" / "js" / "templates_v2.js"
NODE = shutil.which("node") or shutil.which("node.exe") or "node.exe"

CHECKS = r"""
import assert from "node:assert/strict";
import {TEMPLATE_KINDS, validateProjectName, templateFiles, describeTemplates, wizardPlan} from "MODULE_URL";

assert.deepEqual([...TEMPLATE_KINDS], ["cli", "web-app", "gui", "ai", "native"]);
assert.equal(describeTemplates().length, 5);

// every kind produces the four base files, with the name and kind embedded
for (const kind of TEMPLATE_KINDS) {
  const files = templateFiles(kind, "demo-app");
  assert.deepEqual(Object.keys(files).sort(), [".gitignore", "README.md", "src/main.wh", "whisper.toml"]);
  assert.match(files["whisper.toml"], new RegExp(`template = "${kind}"`));
  assert.match(files["whisper.toml"], /name = "demo-app"/);
  assert.match(files["README.md"], /^# demo-app/);
  assert.ok(files["src/main.wh"].includes("fn main():"), `${kind} must define main`);
}

// kind-specific bodies differ and carry their own imports
assert.ok(templateFiles("web-app", "w")["src/main.wh"].includes("import std.ui"));
assert.ok(templateFiles("ai", "a")["src/main.wh"].includes("import ai"));
assert.notEqual(templateFiles("cli", "c")["src/main.wh"], templateFiles("native", "c")["src/main.wh"]);

// name validation
assert.equal(validateProjectName("a"), "a");
assert.equal(validateProjectName("my-app_2"), "my-app_2");
for (const bad of ["", "1abc", "Has-Caps", "has space", "../escape", "x".repeat(65), null, 7]) {
  assert.throws(() => validateProjectName(bad), TypeError, `should reject ${JSON.stringify(bad)}`);
}
assert.equal(validateProjectName("x".repeat(64)).length, 64);

// unknown kind and bad name are rejected before any file is produced
assert.throws(() => templateFiles("mobile", "ok"), RangeError);
assert.throws(() => templateFiles("cli", "Bad Name"), TypeError);

// wizard plan
const plan = wizardPlan("gui", "panel");
assert.equal(plan.kind, "gui");
assert.equal(plan.fileCount, 4);
assert.deepEqual(plan.files, [".gitignore", "README.md", "src/main.wh", "whisper.toml"]);

console.log("WHISP-619 templates_v2: PASS 8/8 checks");
"""


def test_templates_v2_behaviour():
    script = Path(tempfile.mkdtemp()) / "check_templates_v2.mjs"
    script.write_text(CHECKS.replace("MODULE_URL", MODULE.as_uri()), encoding="utf-8")
    proc = subprocess.run([NODE, str(script)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PASS" in proc.stdout
    print(proc.stdout.strip())


if __name__ == "__main__":
    test_templates_v2_behaviour()
    print("WHISP-619 pytest-free run: OK")
