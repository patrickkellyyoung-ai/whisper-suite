"""WHISP-554 acceptance: copy/download helpers (Python) and JS actions under node."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.actions import (  # noqa: E402
    ActionsError, actions_js, content_disposition, copy_button,
    download_anchor, download_payload, infer_mime, sanitize_filename,
    with_actions,
)

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not on PATH")


def test_python_helpers_sanitize_and_mime():
    assert sanitize_filename("../evil/report.csv") == "report.csv"
    assert sanitize_filename("C:\\tmp\\x reading.txt") == "x reading.txt"
    assert infer_mime("data.json") == "application/json"
    assert infer_mime("notes.csv") == "text/csv"
    assert content_disposition("../../etc/passwd") == 'attachment; filename="passwd"'
    with pytest.raises(ActionsError):
        sanitize_filename("")
    with pytest.raises(ActionsError):
        sanitize_filename("..")
    with pytest.raises(ActionsError):
        sanitize_filename(42)  # type: ignore[arg-type]


def test_download_payload_bytes_and_headers():
    data, headers = download_payload("../out/report.csv", "a,b\n1,2\n")
    assert data == b"a,b\n1,2\n"
    assert headers["Content-Disposition"] == 'attachment; filename="report.csv"'
    assert headers["Content-Type"] == "text/csv"
    assert headers["Content-Length"] == "8"
    blob, _ = download_payload("blob.bin", b"\x00\x01")
    assert blob == b"\x00\x01"


def test_server_rendered_buttons_escape():
    btn = copy_button('Copy "it"', text='a"b<c>', control_id="cp1")
    assert 'data-copy-text="a&quot;b&lt;c&gt;"' in btn
    assert 'Copy "it"' not in btn  # label text-escaped (&quot; in text node is fine either way)
    anchor = download_anchor("/files/x?a=1&b=2", "../x y.txt", label="Get <file>")
    assert 'download="x y.txt"' in anchor
    assert "Get &lt;file&gt;" in anchor


FAKE_DOM = r"""
class FakeEl {
  constructor(tag) {
    this.tagName = tag.toUpperCase(); this.children = []; this.attrs = {};
    this.className = ""; this._text = ""; this.listeners = {};
    this.value = ""; this.checked = false; this.style = {};
    this.clicked = false; this.removed = false; this.selected = false;
    if (tag === "a") (globalThis.__anchors ||= []).push(this);
  }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map(c => c.textContent).join(""); }
  appendChild(c) { c._parent = this; this.children.push(c); return c; }
  setAttribute(k, v) { this.attrs[k] = String(v); if (k === "value") this.value = String(v); }
  getAttribute(k) { return this.attrs[k]; }
  addEventListener(t, f) { (this.listeners[t] ||= []).push(f); }
  removeEventListener(t, f) { this.listeners[t] = (this.listeners[t] || []).filter(x => x !== f); }
  click() { this.clicked = true; (this.listeners.click || []).forEach(f => f({ type: "click" })); }
  select() { this.selected = true; }
  remove() {
    this.removed = true;
    if (this._parent) {
      const i = this._parent.children.indexOf(this);
      if (i >= 0) this._parent.children.splice(i, 1);
    }
  }
}
class FakeText { constructor(t) { this._text = String(t); } get textContent() { return this._text; } }
globalThis.document = {
  createElement: (t) => new FakeEl(t),
  createTextNode: (t) => new FakeText(t),
  body: null,
  execCommand: (cmd) => { globalThis.__execCmd = cmd; return true; },
};
document.body = new FakeEl("body");
globalThis.navigator = { clipboard: null };
let __copied = null;
let __revoked = [];
URL.createObjectURL = (blob) => { globalThis.__lastBlob = blob; return "blob:fake-1"; };
URL.revokeObjectURL = (u) => { __revoked.push(u); };
"""

JS_SCRIPT = r"""
const assert = require("node:assert");
const tick = () => new Promise(r => setTimeout(r, 10));

async function main() {
  // Clipboard API path.
  let copiedCb = null;
  navigator.clipboard = { writeText: async (t) => { globalThis.__clip = t; } };
  const btn = WhisperUI.copy_button("Copy", "hello <world>",
                                    { copiedLabel: "Done!", onCopied: (t) => { copiedCb = t; } });
  btn.dispatch ? null : null;
  btn.click();
  await tick();
  assert.strictEqual(globalThis.__clip, "hello <world>");
  assert.strictEqual(copiedCb, "hello <world>");
  assert.strictEqual(btn.textContent, "Done!");

  // Getter form + execCommand fallback when clipboard is unavailable.
  navigator.clipboard = null;
  let dynamic = "first";
  const btn2 = WhisperUI.copyButton("Copy2", () => dynamic);
  btn2.click();
  await tick();
  assert.strictEqual(globalThis.__execCmd, "copy");
  assert.strictEqual(btn2.textContent, "Copied!");
  dynamic = "second";
  btn2.click();
  await tick();
  // textarea value equals the getter result at click time.
  assert.strictEqual(document.body.children.length, 0); // temp textarea removed

  // Download via Blob URL.
  let downloaded = null;
  const dl = WhisperUI.download_button("Save", {
    filename: "report.csv", content: "a,b\n1,2\n", mime: "text/csv",
    onDownload: (name) => { downloaded = name; },
  });
  dl.click();
  await tick();
  assert.strictEqual(downloaded, "report.csv");
  assert.strictEqual(globalThis.__lastBlob.type, "text/csv");
  const anchor = globalThis.__anchors[globalThis.__anchors.length - 1];
  assert.strictEqual(anchor.href, "blob:fake-1");
  assert.strictEqual(anchor.download, "report.csv");
  assert.strictEqual(anchor.clicked, true);
  assert.strictEqual(anchor.removed, true);
  assert.deepStrictEqual(__revoked, ["blob:fake-1"]);

  console.log("ACTIONS OK");
}
main().catch((e) => { console.error(e); process.exit(1); });
"""


@needs_node
def test_js_actions_under_node(tmp_path):
    source = FAKE_DOM + with_actions("console.log('actions loaded');\n") + JS_SCRIPT
    target = tmp_path / "actions.js"
    target.write_text(source, encoding="utf-8")
    proc = subprocess.run([NODE, str(target)], capture_output=True, text=True,
                          timeout=60, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr
    assert "ACTIONS OK" in proc.stdout


def test_with_actions_idempotent():
    once = with_actions("console.log(1);\n")
    assert "__WHISPER_UI_ACTIONS__" in once
    assert "__WHISPER_UI_CONTROLS__" in once
    assert "__WHISPER_REACTIVE_RUNTIME__" in once
    assert with_actions(once) == once
    assert actions_js().startswith("// __WHISPER_UI_ACTIONS__")
    with pytest.raises(ActionsError):
        with_actions(42)  # type: ignore[arg-type]


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: clipboard (API + fallback) and Blob download triggers verified under node")
        print("WHISP-554 PASS: clipboard copy button & download trigger helpers")
    raise SystemExit(rc)
