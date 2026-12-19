"""WHISP-622 acceptance: Whisper IDE v2 beginner playground (ide/js/playground.js)."""
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULE = ROOT / "ide" / "js" / "playground.js"
NODE = shutil.which("node") or shutil.which("node.exe") or "node.exe"

CHECKS = r"""
import assert from "node:assert/strict";
import {SNIPPETS, listSnippets, getSnippet, normalizeOutput, runSnippet, runAll} from "MODULE_URL";

// catalog shape
assert.equal(SNIPPETS.length, 10);
assert.equal(new Set(SNIPPETS.map(s => s.id)).size, 10, "ids must be unique");
for (const s of SNIPPETS) {
  assert.ok(s.title.length > 0 && s.lesson.length > 0, `${s.id} needs title and lesson`);
  assert.ok(s.code.trim().length > 0, `${s.id} needs code`);
  assert.ok(s.expected.length > 0, `${s.id} needs expected output`);
}
assert.equal(listSnippets().length, 10);
assert.equal(Object.keys(listSnippets()[0]).sort().join(","), "id,lesson,title");

// lookup
assert.equal(getSnippet("hello").expected, "hello, world");
assert.throws(() => getSnippet("nope"), RangeError);
getSnippet("hello").code = "mutated";          // returned copy must not mutate catalog
assert.equal(getSnippet("hello").code, 'print("hello, world")');

// normalisation
assert.equal(normalizeOutput("a\r\nb\n\n"), "a\nb");

// runSnippet: correct output passes, wrong output fails, errors are captured
const echoExpected = async (src) => {
  const s = SNIPPETS.find(x => x.code === src);
  return s.expected + "\n";
};
{
  const r = await runSnippet("sorting", echoExpected);
  assert.equal(r.ok, true);
  assert.equal(r.output, "[1, 2, 3]");
}
{
  const r = await runSnippet("sorting", async () => "[3, 2, 1]");
  assert.equal(r.ok, false);
  assert.equal(r.output, "[3, 2, 1]");
}
{
  const r = await runSnippet("lists", async () => { throw new Error("boom"); });
  assert.deepEqual(r, {id: "lists", ok: false, output: "", error: "boom"});
}
await assert.rejects(() => runSnippet("hello", "not-a-fn"), TypeError);

// runAll over every snippet with the expected-output runner
{
  const all = await runAll(echoExpected);
  assert.equal(all.total, 10);
  assert.equal(all.passed, 10);
  assert.ok(all.results.every(r => r.ok));
}
// runAll counts failures precisely
{
  let n = 0;
  const all = await runAll(async () => (n++ % 2 === 0 ? "wrong" : "x"));
  assert.equal(all.total, 10);
  assert.equal(all.passed, 0);
}

console.log("WHISP-622 playground: PASS 8/8 checks");
"""


def test_playground_behaviour():
    script = Path(tempfile.mkdtemp()) / "check_playground.mjs"
    script.write_text(CHECKS.replace("MODULE_URL", MODULE.as_uri()), encoding="utf-8")
    proc = subprocess.run([NODE, str(script)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PASS" in proc.stdout
    print(proc.stdout.strip())


if __name__ == "__main__":
    test_playground_behaviour()
    print("WHISP-622 pytest-free run: OK")
