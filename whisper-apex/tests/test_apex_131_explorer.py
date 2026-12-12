# APEX-131: authorized project file explorer tests (drives ui/js/explorer.js under Node).
#
# Acceptance: executable verification of the authorization boundary -
# traversal escapes, absolute/drive-letter paths, hidden and sensitive
# files denied with reasons; in-root resolution, tree building/
# rendering (XSS-escaped), search, and listing behave exactly.
#
# Run: python tests/test_apex_131_explorer.py
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULE = ROOT / "ui" / "js" / "explorer.js"

NODE_TEST = r"""
const assert = require('assert');
const api = require(process.argv[2]);
const { resolveWithinRoot, isAuthorized, buildTree, renderTreeHtml, searchEntries, formatSize } = api;
const ROOTP = '/project';

// --- in-root resolution ---
assert.deepStrictEqual(resolveWithinRoot('src/main.py', ROOTP), { ok: true, path: '/project/src/main.py', reason: null });
assert.strictEqual(resolveWithinRoot('/project/src/main.py', ROOTP).path, '/project/src/main.py');
assert.strictEqual(resolveWithinRoot('src/../README.md', ROOTP).path, '/project/README.md');
assert.strictEqual(resolveWithinRoot('', ROOTP).path, '/project');
assert.strictEqual(resolveWithinRoot(null, ROOTP).path, '/project');
assert.strictEqual(resolveWithinRoot('./a/./b.txt', ROOTP).path, '/project/a/b.txt');

// --- escapes are rejected, never clamped into a different file ---
for (const bad of ['../etc/passwd', 'a/../../secret.txt', '..\\..\\windows\\system32', '/etc/passwd', 'C:\\Windows\\win.ini']) {
  const r = resolveWithinRoot(bad, ROOTP);
  assert.strictEqual(r.ok, false, bad);
  assert.ok(r.reason, bad);
}
assert.strictEqual(resolveWithinRoot('../x', ROOTP).reason, 'escapes-root');
assert.strictEqual(resolveWithinRoot('a\\..\\..\\x', ROOTP).reason, 'escapes-root');
assert.strictEqual(resolveWithinRoot('C:\\Windows\\x', ROOTP).reason, 'drive-letter-path');
assert.strictEqual(resolveWithinRoot('/etc/passwd', ROOTP).reason, 'outside-root');
assert.strictEqual(resolveWithinRoot('a\0b', ROOTP).reason, 'nul-byte');
assert.strictEqual(isAuthorized('src/main.py', ROOTP), true);
assert.strictEqual(isAuthorized('../secret', ROOTP), false);

// --- hidden + sensitive policy ---
assert.strictEqual(resolveWithinRoot('.git/config', ROOTP).reason, 'hidden-path');
assert.strictEqual(resolveWithinRoot('.env', ROOTP).reason, 'sensitive-file');
assert.strictEqual(resolveWithinRoot('keys/prod.pem', ROOTP).reason, 'sensitive-file');
assert.strictEqual(resolveWithinRoot('config/id_rsa', ROOTP).reason, 'sensitive-file');
assert.strictEqual(resolveWithinRoot('.env', ROOTP, { showHidden: true }).reason, 'sensitive-file',
  'sensitive files stay denied even with hidden shown');
assert.strictEqual(resolveWithinRoot('.hidden/notes.txt', ROOTP, { showHidden: true }).ok, true);

// --- tree build + render (escaped, sorted dirs-first) ---
const entries = [
  { path: 'src/main.py', size: 2048 },
  { path: 'src/util.rs', size: 512 },
  { path: 'README.md', size: 100 },
  { path: '<script>.py', size: 1 },
  { path: 'docs/guide.md', size: 3000 },
];
const tree = buildTree(entries);
assert.deepStrictEqual(tree.children.map(c => c.name), ['docs', 'src', '<script>.py', 'README.md']);
const srcNode = tree.children.find(c => c.name === 'src');
assert.deepStrictEqual(srcNode.children.map(c => c.name), ['main.py', 'util.rs']);
const html = renderTreeHtml(tree, { expandedPaths: ['src', 'docs'] });
assert.ok(!html.includes('<script>.py'), 'unescaped filename leaked');
assert.ok(html.includes('&lt;script&gt;.py'));
assert.ok(html.includes('2.0 KiB'));

// --- search + explorer facade over an index ---
assert.deepStrictEqual(searchEntries(entries, 'MAIN').map(e => e.path), ['src/main.py']);
assert.strictEqual(searchEntries(entries, '').length, entries.length);

const explorer = new api.AuthorizedExplorer({ root: ROOTP, entries: [
  { path: 'src/main.py', size: 10 }, { path: 'src/lib.rs', size: 20 },
  { path: 'README.md', size: 5 }, { path: '.env', size: 3 }, { path: '.git/config', size: 9 },
]});
const rootList = explorer.list();
assert.strictEqual(rootList.ok, true);
assert.deepStrictEqual(rootList.entries.map(e => e.path), ['src', 'README.md']); // .env/.git hidden+sensitive excluded invisible at root listing? directories implicit
const srcList = explorer.list('/project/src');
assert.deepStrictEqual(srcList.entries.map(e => e.path), ['src/lib.rs', 'src/main.py']);
assert.strictEqual(explorer.list('../outside').ok, false);
assert.strictEqual(explorer.list('/project/.env').ok, false);

// --- formatSize ---
assert.strictEqual(formatSize(512), '512 B');
assert.strictEqual(formatSize(2048), '2.0 KiB');
assert.strictEqual(formatSize(3 * 1024 * 1024), '3.0 MiB');

console.log('NODE_EXPLORER_OK');
"""


# --------------------------------------------------------------------------
def test_explorer_under_node():
    assert MODULE.is_file(), "ui/js/explorer.js missing"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        harness = Path(td) / "test_explorer.js"
        harness.write_text(NODE_TEST, encoding="utf-8")
        proc = subprocess.run(["node", str(harness), str(MODULE)],
                              capture_output=True, text=True, timeout=300, cwd=ROOT)
        out = (proc.stdout or "") + (proc.stderr or "")
        assert proc.returncode == 0, out[-2500:]
        assert "NODE_EXPLORER_OK" in proc.stdout


def test_module_file_integrity():
    text = MODULE.read_text(encoding="utf-8")
    for needle in ("resolveWithinRoot", "AuthorizedExplorer", "buildTree",
                   "renderTreeHtml", "SENSITIVE_BASENAMES"):
        assert needle in text, needle
    assert len(text) > 4000


test_explorer_under_node()
test_module_file_integrity()

print("APEX-131 PASS: explorer enforces root authorization (traversal/hidden/sensitive denied) with exact tree/search/render (Node-verified)")
print("APEX131_EXPLORER_OK")
