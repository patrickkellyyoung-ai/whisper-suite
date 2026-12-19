"""WHISP-616 acceptance: Whisper IDE v2 live preview pane (ide/js/live_preview.js)."""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULE = ROOT / "ide" / "js" / "live_preview.js"
NODE = shutil.which("node") or shutil.which("node.exe") or "node.exe"

CHECKS = r"""
import assert from "node:assert/strict";
import {serveUrl, splitLayout, createLivePreview} from "MODULE_URL";

// serveUrl
assert.equal(serveUrl("http://127.0.0.1:8080/"), "http://127.0.0.1:8080/render");
assert.equal(serveUrl("https://x.test", "/preview"), "https://x.test/preview");
assert.throws(() => serveUrl("ftp://bad"), TypeError);
assert.throws(() => serveUrl("http://a", "render"), TypeError);

// splitLayout
assert.deepEqual(splitLayout(1000), {editorWidth: 500, previewWidth: 500});
assert.deepEqual(splitLayout(1000, 0.3), {editorWidth: 300, previewWidth: 700});
assert.deepEqual(splitLayout(1000, 0.01, 200), {editorWidth: 200, previewWidth: 800});
assert.deepEqual(splitLayout(1000, 0.99, 200), {editorWidth: 800, previewWidth: 200});
assert.deepEqual(splitLayout(300, 0.5, 200), {editorWidth: 150, previewWidth: 150});
assert.throws(() => splitLayout(0), RangeError);
assert.throws(() => splitLayout(100, 1), RangeError);

// Manual timers so debounce is observable.
function fakeTimers() {
  const q = new Map(); let id = 0;
  return {
    setTimer: (fn) => { id += 1; q.set(id, fn); return id; },
    clearTimer: (t) => { q.delete(t); },
    fire: () => { const fns = [...q.values()]; q.clear(); fns.forEach(f => f()); },
    count: () => q.size,
  };
}
const tick = () => new Promise(r => setImmediate(r));

// debounce: many updates collapse to one render with the last source
{
  const t = fakeTimers(); const calls = [];
  const p = createLivePreview({base: "http://h", setTimer: t.setTimer, clearTimer: t.clearTimer,
    render: async (url, src) => { calls.push([url, src]); return `<p>${src}</p>`; }});
  p.update("a"); p.update("ab"); p.update("abc");
  assert.equal(t.count(), 1);
  t.fire(); await tick(); await tick();
  assert.deepEqual(calls, [["http://h/render", "abc"]]);
  assert.equal(p.state.status, "ok");
  assert.equal(p.state.html, "<p>abc</p>");
  p.dispose();
}

// stale responses are dropped: slow old render must not overwrite newer output
{
  const resolvers = [];
  const p = createLivePreview({base: "http://h", setTimer: (f) => { f(); return 0; }, clearTimer: () => {},
    render: (url, src) => new Promise(r => resolvers.push([src, r]))});
  p.update("old"); p.update("new");
  // "new" completes first, "old" arrives later
  const byName = Object.fromEntries(resolvers.map(([s, r]) => [s, r]));
  byName["new"]("NEW"); await tick(); await tick();
  assert.equal(p.state.html, "NEW");
  byName["old"]("OLD"); await tick(); await tick();
  assert.equal(p.state.html, "NEW", "stale OLD response must be discarded");
  p.dispose();
}

// render errors surface in state, not as a throw
{
  const t = fakeTimers();
  const p = createLivePreview({base: "http://h", setTimer: t.setTimer, clearTimer: t.clearTimer,
    render: async () => { throw new Error("parse failed at 3:4"); }});
  p.update("bad"); t.fire(); await tick(); await tick();
  assert.equal(p.state.status, "error");
  assert.equal(p.state.error, "parse failed at 3:4");
  assert.equal(p.state.pending, 0);
  p.dispose();
}

// flush renders immediately and cancels a pending debounced timer
{
  const t = fakeTimers(); const calls = [];
  const p = createLivePreview({base: "http://h", setTimer: t.setTimer, clearTimer: t.clearTimer,
    render: async (u, s) => { calls.push(s); return s; }});
  p.update("queued");
  await p.flush("now"); await tick();
  assert.equal(t.count(), 0);
  assert.deepEqual(calls, ["now"]);
  assert.equal(p.state.html, "now");
  p.dispose();
}

// dispose cancels work and rejects further use
{
  const t = fakeTimers(); let rendered = 0;
  const p = createLivePreview({base: "http://h", setTimer: t.setTimer, clearTimer: t.clearTimer,
    render: async () => { rendered += 1; return "x"; }});
  p.update("z"); p.dispose();
  assert.equal(t.count(), 0);
  assert.throws(() => p.update("again"), Error);
  assert.equal(rendered, 0);
}

// onState receives transitions
{
  const seen = []; const t = fakeTimers();
  const p = createLivePreview({base: "http://h", setTimer: t.setTimer, clearTimer: t.clearTimer,
    onState: s => seen.push(s.status), render: async () => "ok"});
  p.update("q"); t.fire(); await tick(); await tick();
  assert.ok(seen.includes("rendering") && seen[seen.length - 1] === "ok");
  p.dispose();
}

console.log("WHISP-616 live_preview: PASS 8/8 checks");
"""


def test_live_preview_module_behaviour():
    script = Path(tempfile.mkdtemp()) / "check_live_preview.mjs"
    module_url = MODULE.as_uri()
    script.write_text(CHECKS.replace("MODULE_URL", module_url), encoding="utf-8")
    proc = subprocess.run([NODE, str(script)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "PASS" in proc.stdout
    print(proc.stdout.strip())


if __name__ == "__main__":
    test_live_preview_module_behaviour()
    print("WHISP-616 pytest-free run: OK")
