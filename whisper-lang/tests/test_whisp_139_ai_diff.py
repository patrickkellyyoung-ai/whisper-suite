"""Acceptance test for WHISP-139: APEX-assisted code edits with user-approved diff preview."""

from __future__ import annotations

import subprocess
from pathlib import Path


def test_ai_diff_manager_requires_explicit_approval() -> None:
    js_path = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang\ide\js\ai_diff.js").as_uri()
    script = f"""
import assert from 'node:assert/strict';
import {{ AiDiffManager, formatUnifiedDiff }} from '{js_path}';

const mgr = new AiDiffManager();
const p1 = mgr.proposeEdit({{
  filePath: 'main.wh',
  originalText: 'let x = 1\\nprint(x)',
  proposedText: 'let x = 2\\nprint(x)',
  reason: 'update constant'
}});

assert.equal(p1.status, 'pending');
assert.equal(p1.stats.additions, 1);
assert.equal(p1.stats.deletions, 1);
assert.ok(p1.diffText.includes('-let x = 1'));
assert.ok(p1.diffText.includes('+let x = 2'));

let applied = false;
mgr.rejectEdit(p1.id, 'not needed');
assert.equal(p1.status, 'rejected');
assert.equal(applied, false);

const p2 = mgr.proposeEdit({{
  filePath: 'main.wh',
  originalText: 'let x = 1',
  proposedText: 'let x = 42',
}});
let written = null;
mgr.approveEdit(p2.id, (fp, content) => {{
  applied = true;
  written = {{ fp, content }};
}});
assert.equal(applied, true);
assert.equal(p2.status, 'applied');
assert.deepEqual(written, {{ fp: 'main.wh', content: 'let x = 42' }});
console.log('WHISP-139 PASS');
"""
    res = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"node failed: {res.stderr}\n{res.stdout}"
    assert "WHISP-139 PASS" in res.stdout


if __name__ == "__main__":
    test_ai_diff_manager_requires_explicit_approval()
    print("WHISP-139 PASS: AI diff preview and approval workflow verified.")
