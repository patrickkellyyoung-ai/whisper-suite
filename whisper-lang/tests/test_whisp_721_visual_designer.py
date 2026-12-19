"""WHISP-721 acceptance: visual designer core + DOM layer verified under node."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DESIGNER = ROOT / "ide" / "js" / "visual_designer.js"

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not on PATH")

CORE_SCRIPT = r"""
const assert = require("node:assert");
const VD = require(process.argv[2]);

// snap-to-grid
assert.strictEqual(VD.snapValue(13, 10), 10);
assert.strictEqual(VD.snapValue(17, 10), 20);
assert.strictEqual(VD.snapValue(7, 0), 7);

// build a tree
const canvas = VD.createCanvas(800, 600);
const panel = VD.createNode("panel", { id: "panel", x: 100, y: 100, w: 300, h: 200 });
const btn = VD.createNode("button", { id: "btn", x: 10, y: 10, w: 80, h: 30,
                                      props: { label: "Go" } });
const field = VD.createNode("input", { id: "field", x: 10, y: 60, w: 160, h: 30 });
panel.children.push(btn, field);
canvas.children.push(panel);

// hit test: deepest wins
assert.strictEqual(VD.hitTest(canvas, 30, 20).id, "btn");
assert.strictEqual(VD.hitTest(canvas, 150, 150).id, "panel");
assert.strictEqual(VD.hitTest(canvas, 50, 50).id, "canvas");

// snapped move
VD.moveNode(canvas, "btn", 23, 47, { grid: 10 });
assert.strictEqual(btn.x, 20);
assert.strictEqual(btn.y, 50);

// resize with minimum clamp
VD.resizeNode(canvas, "btn", 5, 5, { grid: 10 });
assert.strictEqual(btn.w, 20);
assert.strictEqual(btn.h, 20);

// reparent (nesting) + reorder
const res = VD.moveNodeTo(canvas, "field", "canvas", 0);
assert.strictEqual(res.fromId, "panel");
assert.strictEqual(canvas.children[0].id, "field");
assert.strictEqual(panel.children.length, 1);

// cycle rejection: panel into its own child subtree
assert.throws(() => VD.moveNodeTo(canvas, "panel", "btn", 0), /inside itself/);
assert.throws(() => VD.moveNodeTo(canvas, "btn", "btn", 0), /inside itself/);

// drop target resolution excludes the dragged subtree
const target = VD.findDropTarget(canvas, "btn", 350, 250);
assert.strictEqual(target.parentId, "panel");

// undo/redo history
const hist = new VD.UndoStack();
hist.reset(canvas);
btn.x = 999;
hist.push(canvas);
assert.strictEqual(hist.canUndo, true);
const back = hist.undo();
assert.strictEqual(back.children.find(c => c.id === "panel").children[0].x, 20);
assert.strictEqual(hist.canRedo, true);
const fwd = hist.redo();
assert.strictEqual(fwd.children.find(c => c.id === "panel").children[0].x, 999);
assert.strictEqual(hist.undo().children.find(c => c.id === "panel").children[0].x, 20);
console.log("CORE OK");
"""

FAKE_DOM = r"""
class FakeEl {
  constructor(tag) {
    this.tagName = tag.toUpperCase(); this.children = []; this.attrs = {};
    this.className = ""; this._text = ""; this.listeners = {}; this.style = {};
  }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map(c => c.textContent).join(""); }
  appendChild(c) { c._parent = this; this.children.push(c); return c; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k]; }
  addEventListener(t, f) { (this.listeners[t] ||= []).push(f); }
  removeEventListener(t, f) { this.listeners[t] = (this.listeners[t] || []).filter(x => x !== f); }
  dispatch(t, ev = {}) { (this.listeners[t] || []).forEach(f => f({ type: t, preventDefault() {}, stopPropagation() {}, ...ev })); }
}
class FakeText { constructor(t) { this._text = String(t); } get textContent() { return this._text; } }
const docListeners = {};
globalThis.document = {
  createElement: (t) => new FakeEl(t),
  createTextNode: (t) => new FakeText(t),
  addEventListener(t, f) { (docListeners[t] ||= []).push(f); },
  removeEventListener(t, f) { docListeners[t] = (docListeners[t] || []).filter(x => x !== f); },
  dispatch(t, ev = {}) { (docListeners[t] || []).slice().forEach(f => f({ type: t, preventDefault() {}, ...ev })); },
};
"""

DOM_SCRIPT = r"""
const assert = require("node:assert");
const VD = require(process.argv[2]);
const container = document.createElement("div");
const changes = [];
const initial = VD.createCanvas(800, 600);
initial.children.push(VD.createNode("button", {
  id: "btn", x: 10, y: 10, w: 80, h: 30, props: { label: "Go" } }));
const designer = VD.initDesigner(container, {
  grid: 10, initial, onChange: (s) => changes.push(s),
});
assert.ok(container.children.length >= 1);
const canvasEl = designer.canvasEl;
assert.strictEqual(canvasEl.children.length, 1);
const btnEl = canvasEl.children[0];
assert.strictEqual(btnEl.attrs["data-node-id"], "btn");
assert.ok(btnEl.textContent.includes("Go"));

// click-to-select renders the selected class on a fresh node element
btnEl.dispatch("click");
assert.strictEqual(designer.getSelectedId(), "btn");
const selectedEl = designer.canvasEl.children[0];
assert.ok(selectedEl.className.includes("vd-selected"));

// drag with snap-to-grid: down at (15,15), move to (28,47), up
selectedEl.dispatch("pointerdown", { clientX: 15, clientY: 15 });
document.dispatch("pointermove", { clientX: 38, clientY: 62 });
document.dispatch("pointerup", { clientX: 38, clientY: 62 });
const after = designer.getState();
const btnAfter = after.children[0];
assert.strictEqual(btnAfter.x, 30);   // 10 + (38-15)=33 -> snapped 30
assert.strictEqual(btnAfter.y, 60);   // 10 + (62-15)=57 -> snapped 60
assert.ok(changes.length >= 1);

// undo restores the pre-drag position (snapped), redo replays it
assert.ok(designer.canUndo());
designer.undo();
assert.strictEqual(designer.getState().children[0].x, 10);
assert.ok(designer.canRedo());
designer.redo();
assert.strictEqual(designer.getState().children[0].x, 30);
console.log("DOM OK");
"""


def _node_ok(tmp_path, name, source):
    target = tmp_path / name
    target.write_text(source, encoding="utf-8")
    proc = subprocess.run([NODE, str(target), str(DESIGNER)],
                          capture_output=True, text=True, timeout=120,
                          stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_designer_file_exists_and_parses():
    assert DESIGNER.is_file()
    text = DESIGNER.read_text(encoding="utf-8")
    assert len(text) > 3000
    assert "VisualDesigner" in text and "initDesigner" in text


@needs_node
def test_node_syntax_check(tmp_path):
    proc = subprocess.run([NODE, "--check", str(DESIGNER)], capture_output=True,
                          text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr


@needs_node
def test_pure_core(tmp_path):
    out = _node_ok(tmp_path, "core.js", CORE_SCRIPT)
    assert "CORE OK" in out


@needs_node
def test_dom_layer_drag_snap_undo(tmp_path):
    out = _node_ok(tmp_path, "dom.js", FAKE_DOM + DOM_SCRIPT)
    assert "DOM OK" in out


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: snap/move/nest/undo core + DOM drag/selection verified under node")
        print("WHISP-721 PASS: visual studio-style drag-and-drop UI canvas & layout grid")
    raise SystemExit(rc)
