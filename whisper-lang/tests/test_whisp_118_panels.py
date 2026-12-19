"""WHISP-118 acceptance tests: resizable editor / terminal / explorer / diagnostics layout.

The module is real browser-free JS (UMD, CommonJS-requireable), so the tests drive it under Node
exactly as the IDE would: drags, clamps, collapse/expand, keyboard nudges, persistence and the DOM
string it emits.  Layout invariants (a split's total never changes, no pane below its minimum) are
asserted after every mutation, not just on the happy path.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "ide" / "js" / "panels.js"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="node is required to run the IDE layout module")


def run_node(script: str) -> str:
    proc = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"node failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return proc.stdout


PREAMBLE = f"""
const {{ PanelLayout, createIDELayout, LayoutError }} = require({json.dumps(str(MODULE))});
const assert = (cond, msg) => {{ if (!cond) throw new Error(msg); }};
const close = (a, b, msg) => assert(Math.abs(a - b) < 1e-6, `${{msg}}: ${{a}} != ${{b}}`);
"""


def test_module_exists_and_exports_the_layout_api():
    assert MODULE.exists(), f"missing {MODULE}"
    source = MODULE.read_text(encoding="utf-8")
    assert "class PanelLayout" in source and "createIDELayout" in source
    out = run_node(PREAMBLE + """
const layout = createIDELayout();
assert(layout.panes().length === 4, "expected four panes");
const ids = layout.panes().map(p => p.id).sort().join(",");
assert(ids === "diagnostics,editor,explorer,terminal", "unexpected panes: " + ids);
assert(layout.getSplit("root").direction === "row", "root must be a row split");
assert(layout.getSplit("center").direction === "column", "center must be a column split");
console.log("SHAPE_OK");
""")
    assert "SHAPE_OK" in out


def test_resize_moves_space_between_neighbours_and_keeps_the_total():
    out = run_node(PREAMBLE + """
const layout = createIDELayout();
const root = layout.getSplit("root");
const total = layout.totalOf("root");
close(total, 1440, "root total");

const applied = layout.resize("root", 0, 60);          // explorer grows, centre shrinks
close(applied, 60, "applied");
close(layout.sizeOf("explorer"), 320, "explorer");
close(layout.sizeOf("diagnostics"), 320, "diagnostics untouched");
close(layout.totalOf("root"), total, "total preserved");

// dragging far past the minimum is clamped, and the reported delta is the real one
const clamped = layout.resize("root", 0, -1000);
close(layout.sizeOf("explorer"), 180, "explorer min 180");
close(clamped, -140, "clamped delta");
close(layout.totalOf("root"), total, "total still preserved");

// maxSize clamps growth too (explorer max 480)
layout.resize("root", 0, 9999);
close(layout.sizeOf("explorer"), 480, "explorer max 480");
close(layout.totalOf("root"), total, "total preserved after max");

    // nested split: dragging up grows the terminal only until its maxSize (480)
    const centerTotal = layout.totalOf("center");
    const appliedUp = layout.resize("center", 0, -9999);
    close(layout.sizeOf("terminal"), 480, "terminal max 480");
    close(appliedUp, -200, "only the space the terminal could take was moved");
    close(layout.sizeOf("editor"), 420, "editor keeps the rest");
    close(layout.totalOf("center"), centerTotal, "center total preserved");
    // and shrinking it stops at its own minimum (120)
    layout.resize("center", 0, 9999);
    close(layout.sizeOf("terminal"), 120, "terminal min 120");
    close(layout.sizeOf("editor"), 780, "editor takes the freed space");
    close(layout.totalOf("center"), centerTotal, "center total preserved after shrink");
console.log("RESIZE_OK");
""")
    assert "RESIZE_OK" in out


def test_set_size_and_nudge_stay_within_limits():
    out = run_node(PREAMBLE + """
const layout = createIDELayout();
close(layout.setSize("explorer", 300), 300, "setSize");
close(layout.totalOf("root"), 1440, "total after setSize");
close(layout.setSize("explorer", 9999), 480, "setSize clamps to maxSize");
close(layout.setSize("explorer", 10), 180, "setSize clamps to minSize");

const before = layout.sizeOf("explorer");
// a row split ignores vertical nudges, honours horizontal ones
close(layout.nudge("explorer", "up", 40), 0, "vertical nudge on a row split is a no-op");
close(layout.nudge("explorer", "right", 20), 20, "right nudge");
close(layout.sizeOf("explorer"), before + 20, "nudge applied");
close(layout.nudge("explorer", "left", 20), -20, "left nudge");
close(layout.sizeOf("explorer"), before, "nudged back");

// the rightmost pane nudges its left handle
const diag = layout.sizeOf("diagnostics");
layout.nudge("diagnostics", "left", 30);
close(layout.sizeOf("diagnostics"), diag + 30, "rightmost pane grows leftwards");
console.log("NUDGE_OK");
""")
    assert "NUDGE_OK" in out


def test_collapse_and_expand_restore_space():
    out = run_node(PREAMBLE + """
const layout = createIDELayout();
const events = [];
layout.onChange = (e) => events.push(e);
const editorBefore = layout.sizeOf("editor");
assert(layout.collapse("terminal") === true, "collapse should report a change");
close(layout.sizeOf("terminal"), 0, "collapsed pane occupies nothing");
close(layout.sizeOf("editor"), editorBefore + 280, "space handed to the sibling");
assert(layout.getPane("terminal").collapsed === true, "collapsed flag set");
assert(layout.collapse("terminal") === false, "second collapse is a no-op");
close(layout.resize("center", 0, 50), 0, "a collapsed pane cannot be resized into");

assert(layout.expand("terminal") === true, "expand should report a change");
close(layout.sizeOf("terminal"), 280, "terminal restored");
close(layout.sizeOf("editor"), editorBefore, "editor back to its size");
assert(layout.getPane("terminal").collapsed === false, "collapsed flag cleared");
assert(events.some(e => e.type === "collapse") && events.some(e => e.type === "expand"), "events emitted");

layout.collapse("editor");
assert(layout.renderHTML().includes("whisper-pane-editor hidden"), "collapsed pane is hidden in the DOM");
console.log("COLLAPSE_OK");
""")
    assert "COLLAPSE_OK" in out


def test_serialize_round_trip_preserves_tree_and_sizes():
    out = run_node(PREAMBLE + """
const layout = createIDELayout();
layout.setSize("explorer", 333);
layout.resize("center", 0, -80);
layout.collapse("diagnostics");
const json = layout.serialize();
assert(typeof json === "string", "serialize returns JSON text");
const parsed = JSON.parse(json);
assert(parsed.root.type === "split" && parsed.root.children.length === 3, "root shape persisted");

const restored = PanelLayout.deserialize(json);
close(restored.sizeOf("explorer"), layout.sizeOf("explorer"), "explorer size restored");
close(restored.sizeOf("explorer"), 333 + 320, "collapsed diagnostics handed its 320px to the explorer");
close(restored.sizeOf("terminal"), layout.sizeOf("terminal"), "terminal size restored");
assert(restored.getPane("diagnostics").collapsed === true, "collapsed state restored");
close(restored.totalOf("root"), 1440, "root total restored");
assert(restored.renderHTML() === layout.renderHTML(), "render after restore is identical");
console.log("SERIALIZE_OK");
""")
    assert "SERIALIZE_OK" in out


def test_render_html_contains_panes_and_one_handle_per_boundary():
    out = run_node(PREAMBLE + """
const layout = createIDELayout();
const html = layout.renderHTML();
for (const id of ["explorer", "editor", "terminal", "diagnostics"]) {
  assert(html.includes('data-pane="' + id + '"'), "missing pane " + id);
}
const handles = (html.match(/whisper-resize-handle/g) || []).length;
assert(handles === 3, "expected 3 handles (2 in root, 1 in center), got " + handles);
assert(html.includes('data-split="root"') && html.includes('data-split="center"'), "split ids missing");
assert(html.includes('aria-orientation="vertical"'), "row split handles are vertical");
assert(html.includes('aria-orientation="horizontal"'), "column split handles are horizontal");
assert(html.includes("width:1440px") && html.includes("height:900px"), "container size missing");

const custom = new PanelLayout({root: {type: "pane", id: "only", title: 'a "quoted" <title>'}});
assert(custom.renderHTML().includes("&quot;quoted&quot; &lt;title&gt;"), "titles must be escaped");
console.log("RENDER_OK");
""")
    assert "RENDER_OK" in out


def test_invalid_operations_raise_typed_errors():
    out = run_node(PREAMBLE + """
const layout = createIDELayout();
const expect = (code, fn, msg) => {
  try { fn(); } catch (e) {
    assert(e instanceof LayoutError, msg + ": wrong error type " + e);
    assert(e.code === code, msg + ": expected " + code + " got " + e.code);
    return;
  }
  throw new Error(msg + ": did not throw");
};
expect("BAD_INDEX", () => layout.resize("root", 2, 10), "handle index out of range");
expect("BAD_INDEX", () => layout.resize("root", -1, 10), "negative handle index");
expect("UNKNOWN_SPLIT", () => layout.resize("nope", 0, 10), "missing split");
expect("UNKNOWN_PANE", () => layout.sizeOf("nope"), "missing pane");
expect("BAD_SIZE", () => layout.resize("root", 0, NaN), "NaN delta");
expect("BAD_SIZE", () => layout.setSize("explorer", -5), "negative size");
expect("BAD_DIRECTION", () => layout.nudge("explorer", "sideways", 10), "bad direction");
expect("BAD_SPLIT", () => new PanelLayout({root: {type: "split", direction: "diagonal", children: [{type: "pane", id: "a"}]}}), "bad split direction");
expect("BAD_NODE", () => new PanelLayout({root: {type: "widget"}}), "bad node type");
expect("DUPLICATE_ID", () => new PanelLayout({root: {type: "split", direction: "row", children: [{type: "pane", id: "x"}, {type: "pane", id: "x"}]}}), "duplicate pane id");
layout.collapse("terminal");
expect("COLLAPSED", () => layout.setSize("terminal", 200), "setSize on collapsed pane");
console.log("ERRORS_OK");
""")
    assert "ERRORS_OK" in out


if __name__ == "__main__":
    for name, func in sorted(globals().items()):
        if name.startswith("test_") and callable(func):
            func()
    print("WHISP-118 PASS: resizable panel tree with clamped drags, collapse, persistence and DOM output")
