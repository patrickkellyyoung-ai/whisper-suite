"""WHISP-134 acceptance tests: interactive call-stack frame navigator.

The navigator is driven under Node exactly as the IDE drives it — with a Debug Adapter Protocol
``stackTrace`` payload — and every behaviour (selection, clamping, windows, filtering, recursion
folding, editor hand-off, persistence, DOM output) is asserted against the frame data itself.
"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "ide" / "js" / "callstack.js"
NODE = shutil.which("node")

pytestmark = pytest.mark.skipif(NODE is None, reason="node is required to run the IDE navigator")


def run_node(body: str) -> str:
    script = (
        f"const {{ CallStackNavigator, DebugError }} = require({json.dumps(str(MODULE))});\n"
        "const assert = (cond, msg) => { if (!cond) throw new Error(msg); };\n"
        "const eq = (a, b, msg) => assert(a === b, `${msg}: ${JSON.stringify(a)} != ${JSON.stringify(b)}`);\n"
        + body
    )
    proc = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"node failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return proc.stdout


STACK = """
const stack = {
  stackFrames: [
    { id: 101, name: "div", source: { path: "C:/proj/src/math.wh" }, line: 42, column: 9 },
    { id: 102, name: "run", source: { path: "C:/proj/src/math.wh" }, line: 88, column: 3 },
    { id: 103, name: "main", source: { path: "C:/proj/src/main.wh" }, line: 7, column: 1 },
    { id: 104, name: "div", source: { path: "C:/proj/src/math.wh" }, line: 42, column: 9 },
    { id: 105, name: "div", source: { path: "C:/proj/src/math.wh" }, line: 42, column: 9 },
    { id: 106, name: "boot", source: { path: "C:/proj/src/main.wh" }, line: 1, column: 1, library: true }
  ]
};
"""


def test_load_normalises_dap_frames():
    out = run_node(STACK + """
const nav = new CallStackNavigator({ frames: stack });
eq(nav.frameCount, 6, "frame count");
const frames = nav.getAll();
eq(frames[0].file, "math.wh", "basename");
eq(frames[2].file, "main.wh", "second file basename");
eq(frames[0].path, "C:/proj/src/math.wh", "full path kept");
eq(frames[5].library, true, "library flag kept");
eq(frames[0].index, 0, "index assigned");
eq(frames[1].endLine, null, "missing endLine defaults to null");
let frozen = false;
try { frames[0].name = "changed"; } catch (e) { frozen = true; }
assert(frozen || frames[0].name === "div", "frames must be frozen");
assert(!nav.current().collapsed, "collapsed is a view concern, not a frame field");
console.log("LOAD_OK");
""")
    assert "LOAD_OK" in out


def test_selection_moves_and_clamps_at_both_ends():
    out = run_node(STACK + """
const seen = [];
const nav = new CallStackNavigator({ frames: stack, onSelect: (frame, index) => seen.push(index + ":" + frame.id) });
eq(nav.selectedIndex, 0, "starts at the innermost frame");

eq(nav.up(), 1, "up moves outwards");
eq(nav.current().name, "run", "current frame");
eq(nav.down(), 0, "down moves inwards");
eq(nav.down(), null, "down at the bottom is a no-op");
eq(nav.up(), 1, "up again");
eq(nav.top().id, 106, "top jumps to the outermost frame");
eq(nav.up(), null, "up at the top is a no-op");
eq(nav.selectedIndex, 5, "selection unchanged at the top");
eq(nav.bottom().id, 101, "bottom jumps to frame 0");
assert(nav.selectFrameById(104).id === 104, "select by id");
assert(seen.includes("0:101") && seen.includes("5:106"), "onSelect fired for real moves");
eq(seen.length, 7, "one event per real move, none for clamped no-ops: " + seen.join(","));
console.log("SELECT_OK");
""")
    assert "SELECT_OK" in out


def test_keyboard_actions_and_labels():
    out = run_node(STACK + """
const events = [];
const nav = new CallStackNavigator({ frames: stack, onChange: (e) => events.push(e) });
eq(nav.key("up"), 1, "arrow up");
eq(nav.key("down"), 0, "arrow down");
eq(nav.key("end"), 5, "end key");
eq(nav.key("home"), 0, "home key");
eq(nav.key("enter"), 0, "enter keeps the selection");
assert(events.some(e => e.type === "activate" && e.frameId === 101), "enter activates the current frame");
assert(events.some(e => e.type === "top") === false, "selection events, not key names, are reported");
eq(nav.label(2), "main.wh:7:1 in main", "label format");
let code = null;
try { nav.key("sideways"); } catch (e) { code = e.code; }
eq(code, "BAD_ACTION", "unknown action");
let typeError = null;
try { nav.key(5); } catch (e) { typeError = e.code; }
eq(typeError, "BAD_ACTION", "non-string action");
console.log("KEYS_OK");
""")
    assert "KEYS_OK" in out


def test_breadcrumb_and_editor_location_follow_the_selection():
    out = run_node(STACK + """
const nav = new CallStackNavigator({ frames: stack });
eq(nav.breadcrumb(), "div <- run <- main <- div <- div <- boot", "innermost-first chain");
nav.select(2);
eq(nav.breadcrumb(), "main <- div <- div <- boot", "chain trimmed to the selection");
eq(nav.breadcrumb(" > "), "main > div > div > boot", "custom separator");
const loc = nav.toEditorLocation();
eq(loc.path, "C:/proj/src/main.wh", "path");
eq(loc.line, 7, "line");
eq(loc.column, 1, "column");
eq(loc.frameId, 103, "frame id");
const empty = new CallStackNavigator({});
eq(empty.breadcrumb(), "", "empty breadcrumb");
let code = null;
try { empty.toEditorLocation(); } catch (e) { code = e.code; }
eq(code, "EMPTY_STACK", "empty stack has no location");
console.log("BREADCRUMB_OK");
""")
    assert "BREADCRUMB_OK" in out


def test_window_centres_on_selection_and_reports_more_rows():
    out = run_node(STACK + """
const nav = new CallStackNavigator({ frames: stack });
let win = nav.window(3);
eq(win.start, 0, "clamped at the bottom");
eq(win.end, 3, "end");
eq(win.hasMoreAbove, false, "no rows above");
eq(win.hasMoreBelow, true, "rows below");
nav.select(3);
win = nav.window(3);
eq(win.start, 2, "centred");
eq(win.end, 5, "centred end");
eq(win.selected, 3, "selected index");
assert(win.hasMoreAbove && win.hasMoreBelow, "both directions have more");
nav.top();
win = nav.window(3);
eq(win.end, 6, "clamped at the top");
eq(win.hasMoreBelow, false, "no rows below at the top");
const all = nav.window(50);
eq(all.start, 0, "oversized window starts at 0");
eq(all.end, 6, "oversized window is capped at the frame count");
let code = null;
try { nav.window(0); } catch (e) { code = e.code; }
eq(code, "BAD_SIZE", "window size must be positive");
console.log("WINDOW_OK");
""")
    assert "WINDOW_OK" in out


def test_filter_keeps_the_selected_frame_and_folds_recursion():
    out = run_node(STACK + """
const nav = new CallStackNavigator({ frames: stack });
nav.select(2);                                        // main.wh
const ours = nav.filter((frame) => frame.path.includes("main"));
eq(ours.frameCount, 2, "two frames in main.wh");
eq(ours.selectedIndex, 0, "selection kept by frame id");
eq(ours.current().id, 103, "same frame selected");

const folded = new CallStackNavigator({ frames: stack });
eq(folded.collapseRecursions(), 1, "one consecutive run of div frames (indices 3 and 4)");
assert(folded.isCollapsed(105), "the inner duplicate (frame index 4) is folded");
assert(!folded.isCollapsed(104), "the first frame of the run stays visible");
assert(!folded.isCollapsed(106), "a non-recursive frame is untouched");
eq(folded.visibleFrames().length, 5, "folded row hidden");
folded.select(4);
eq(folded.visibleFrames().length, 6, "the folded row is shown again because it is selected");
assert(folded.visibleFrames().some(f => f.index === 4 && f.collapsed === true), "selected row flagged collapsed");
assert(!folded.visibleFrames().every(f => f.collapsed), "siblings are not flagged");
eq(folded.toggleCollapsed(105), false, "toggle expands");
assert(!folded.isCollapsed(105), "no longer collapsed");
eq(folded.visibleFrames().length, 6, "expanded row visible");
let code = null;
try { folded.toggleCollapsed(999); } catch (e) { code = e.code; }
eq(code, "BAD_FRAME", "unknown frame id");
console.log("FILTER_OK");
""")
    assert "FILTER_OK" in out


def test_render_html_marks_selection_and_escapes_names():
    out = run_node(STACK + """
const nav = new CallStackNavigator({ frames: stack });
nav.select(1);
const html = nav.renderHTML();
assert(html.includes('role="listbox"'), "listbox role");
assert(html.includes('aria-selected="true"'), "selected row flagged");
eq((html.match(/aria-selected="true"/g) || []).length, 1, "exactly one selected row");
assert(html.includes("data-frame-id=\\"102\\""), "frame id attribute");
assert(html.includes("padding-left:12px"), "indentation grows with depth");
assert(html.includes("main.wh:7:1"), "location text");

const tricky = new CallStackNavigator({ frames: [
  { id: 1, name: 'x"><script>', source: { path: "a<b.wh" }, line: 1, column: 1 }
]});
const escaped = tricky.renderHTML();
assert(!escaped.includes("<script>"), "names must be escaped");
assert(escaped.includes("&quot;&gt;&lt;script&gt;"), "escaped name present");
assert(escaped.includes("a&lt;b.wh"), "escaped path present");
console.log("RENDER_OK");
""")
    assert "RENDER_OK" in out


def test_serialize_round_trip_and_validation_errors():
    out = run_node(STACK + """
const nav = new CallStackNavigator({ frames: stack });
nav.select(3);
nav.collapseRecursions();
const restored = CallStackNavigator.deserialize(nav.serialize());
eq(restored.frameCount, 6, "frames restored");
eq(restored.selectedIndex, 3, "selection restored");
assert(restored.isCollapsed(105) && !restored.isCollapsed(104), "collapsed ids restored");
eq(restored.current().id, 104, "current frame restored");
assert(restored.renderHTML() === nav.renderHTML(), "render identical after restore");

const expect = (code, fn, msg) => {
  try { fn(); } catch (e) {
    assert(e instanceof DebugError, msg + ": wrong type " + e);
    eq(e.code, code, msg);
    return;
  }
  throw new Error(msg + ": did not throw");
};
expect("BAD_INDEX", () => nav.select(99), "select out of range");
expect("BAD_INDEX", () => nav.select(-1), "negative select");
expect("BAD_FRAME", () => new CallStackNavigator({ frames: [{ id: 1, name: "x", line: 3 }] }), "frame without a path");
expect("BAD_FRAME", () => new CallStackNavigator({ frames: [{ id: 1, name: "x", source: { path: "a.wh" }, line: 0 }] }), "line must be >= 1");
expect("BAD_FRAME", () => new CallStackNavigator({ frames: [{ id: 1, name: "x", source: { path: "a.wh" }, line: 1, column: 0 }] }), "column must be >= 1");
expect("BAD_FRAME", () => new CallStackNavigator({ frames: [{ id: 7, name: "a", source: { path: "a.wh" }, line: 1 }, { id: 7, name: "b", source: { path: "b.wh" }, line: 2 }] }), "duplicate ids");
expect("BAD_FRAME", () => nav.load({}), "missing stackFrames");
expect("BAD_FRAME", () => nav.filter("nope"), "predicate must be a function");
expect("BAD_FRAME", () => nav.selectFrameById(4242), "unknown frame id");
expect("BAD_FRAME", () => CallStackNavigator.deserialize('{"selected": 1}'), "unserializable payload");
console.log("SERIALIZE_OK");
""")
    assert "SERIALIZE_OK" in out


if __name__ == "__main__":
    for name, func in sorted(globals().items()):
        if name.startswith("test_") and callable(func):
            func()
    print("WHISP-134 PASS: call-stack navigator with clamped selection, windows, recursion folding and DAP persistence")
