# APEX-133: live unified diff viewer tests.
#
# Drives ui/js/diff_viewer.js under Node: unified-diff parsing (exact
# line numbers/stats), XSS-safe rendering, inline change highlighting,
# and makeUnifiedDiff round-trips (reconstructing the new text from
# the generated hunks must reproduce the target exactly).
#
# Run: python tests/test_apex_133_diff_viewer.py
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULE = ROOT / "ui" / "js" / "diff_viewer.js"

NODE_TEST = r"""
const assert = require('assert');
const path = require('path');
const api = require(process.argv[2]);

// --- parse: two files, exact line numbers and stats ---
const sample = [
  '--- a/app.py',
  '+++ b/app.py',
  '@@ -1,3 +1,4 @@',
  ' line1',
  '-old_value',
  '+new_value',
  '+extra',
  ' line3',
  '--- a/util.py',
  '+++ b/util.py',
  '@@ -10,2 +10,1 @@',
  ' keep',
  '-gone',
  '\\ No newline at end of file',
  ''
].join('\n');
const parsed = api.parseUnifiedDiff(sample);
assert.strictEqual(parsed.length, 2);
assert.strictEqual(parsed[0].oldPath, 'a/app.py');
assert.strictEqual(parsed[0].additions, 2);
assert.strictEqual(parsed[0].deletions, 1);
const h0 = parsed[0].hunks[0];
assert.deepStrictEqual([h0.oldStart, h0.oldLines, h0.newStart, h0.newLines], [1, 3, 1, 4]);
assert.deepStrictEqual(h0.lines.map(l => [l.type, l.oldNo, l.newNo]), [
  ['context', 1, 1], ['del', 2, null], ['add', null, 2], ['add', null, 3], ['context', 3, 4],
]);
assert.strictEqual(parsed[1].hunks[0].lines[2].type, 'meta');
const stats = api.diffStats(parsed);
assert.deepStrictEqual(stats, { filesChanged: 2, additions: 2, deletions: 2, net: 0 });

// --- render: escaped, structured, carries line numbers ---
const xss = ['--- a/x.js', '+++ b/x.js', '@@ -1,1 +1,1 @@', '-<script>alert(1)</script>', '+<img onerror=alert(2)>'].join('\n');
const html = api.renderDiffHtml(xss);
assert.ok(!html.includes('<script>alert(1)</script>'), 'raw script tag leaked');
assert.ok(html.includes('&lt;') && html.includes('&gt;'), 'escaped angle brackets missing');
assert.ok(html.includes('diff-del') && html.includes('diff-add'));
assert.ok(html.includes('data-additions="1"'));

// --- inline highlighting ---
const inl = api.inlineChangeHtml('const total = price *qty;', 'const total = price * quantity;');
assert.ok(inl.newHtml.includes('diff-inline-add'));
assert.ok(inl.oldHtml.includes('const total = price *'));

// --- makeUnifiedDiff round-trip: reconstruct new text from hunks ---
function applyDiff(oldText, diffText) {
  const files = api.parseUnifiedDiff(diffText);
  assert.strictEqual(files.length, 1);
  const oldLines = oldText.length ? oldText.split('\n') : [];
  const out = [];
  let cursor = 0; // index into oldLines
  for (const hunk of files[0].hunks) {
    const startIdx = hunk.oldStart - 1;
    while (cursor < startIdx) { out.push(oldLines[cursor]); cursor += 1; }
    for (const line of hunk.lines) {
      if (line.type === 'context') { out.push(line.content); cursor += 1; }
      else if (line.type === 'add') { out.push(line.content); }
      else if (line.type === 'del') { cursor += 1; }
    }
  }
  while (cursor < oldLines.length) { out.push(oldLines[cursor]); cursor += 1; }
  return out.join('\n');
}

const cases = [
  ['one\ntwo\nthree\n', 'one\nTWO\nthree\nfour\n'],
  ['a\nb\nc\nd\ne\nf\ng\n', 'a\nb\nX\nY\ne\nf\ng\n'],
  ['', 'brand\nnew\n'],
  ['gone\nall\n', ''],
  ['same\nlines\n', 'same\nlines\n'],
];
for (const [oldT, newT] of cases) {
  const diff = api.makeUnifiedDiff(oldT, newT, 'a/f.txt', 'b/f.txt');
  if (oldT === newT) { assert.strictEqual(diff, ''); continue; }
  assert.ok(diff.startsWith('--- a/f.txt\n+++ b/f.txt\n@@ '), diff);
  const reconstructed = applyDiff(oldT.replace(/\n$/, ''), diff);
  assert.strictEqual(reconstructed, newT.replace(/\n$/, ''), `roundtrip failed:\n${diff}`);
}

// --- viewer component (no DOM container required) ---
const viewer = new api.DiffViewer(null);
viewer.setTexts('a\nb\n', 'a\nB\nc\n', 'a/f', 'b/f');
assert.deepStrictEqual(viewer.stats(), { filesChanged: 1, additions: 2, deletions: 1, net: 1 });
assert.ok(viewer.currentText.includes('@@ '));

console.log('NODE_DIFF_VIEWER_OK');
"""


# --------------------------------------------------------------------------
def test_diff_viewer_under_node():
    assert MODULE.is_file(), "ui/js/diff_viewer.js missing"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        harness = Path(td) / "test_diff.js"
        harness.write_text(NODE_TEST, encoding="utf-8")
        proc = subprocess.run(["node", str(harness), str(MODULE)],
                              capture_output=True, text=True, timeout=300, cwd=ROOT)
        out = (proc.stdout or "") + (proc.stderr or "")
        assert proc.returncode == 0, out[-2500:]
        assert "NODE_DIFF_VIEWER_OK" in proc.stdout


def test_module_file_integrity():
    text = MODULE.read_text(encoding="utf-8")
    for needle in ("parseUnifiedDiff", "makeUnifiedDiff", "renderDiffHtml",
                   "DiffViewer", "inlineChangeHtml"):
        assert needle in text, needle
    assert len(text) > 4000


test_diff_viewer_under_node()
test_module_file_integrity()

print("APEX-133 PASS: unified diff viewer parses/renders safely and round-trips generated diffs exactly (Node-verified)")
print("APEX133_DIFF_VIEWER_OK")
