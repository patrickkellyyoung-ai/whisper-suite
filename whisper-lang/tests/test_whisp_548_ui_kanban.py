"""WHISP-548 acceptance: kanban model moves + drag-drop component under node."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.kanban import (  # noqa: E402
    KanbanError, find_card, kanban_js, move_card, normalize_board,
    render_kanban_html, with_kanban,
)

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not on PATH")

BOARD = {
    "columns": [
        {"id": "todo", "title": "To Do", "cards": [
            {"id": "c1", "title": "Write spec"},
            {"id": "c2", "title": "Build it"},
        ]},
        {"id": "done", "title": "Done", "cards": [
            {"id": "c3", "title": "Ship it"},
        ]},
    ]
}


def test_normalize_and_find():
    board = normalize_board(BOARD)
    assert find_card(board, "c2") == ("todo", 1)
    assert find_card(board, "nope") is None
    with pytest.raises(KanbanError, match="duplicate card"):
        normalize_board({"columns": [{"id": "a", "cards": [{"id": "x", "title": "t"}]},
                                     {"id": "b", "cards": [{"id": "x", "title": "u"}]}]})
    with pytest.raises(KanbanError):
        normalize_board({"columns": [{"id": "a"}, {"id": "a"}]})
    with pytest.raises(KanbanError):
        normalize_board({"nope": []})


def test_move_card_semantics():
    moved = move_card(BOARD, "c1", "done", 0)
    cols = {c["id"]: [card["id"] for card in c["cards"]] for c in moved["columns"]}
    assert cols == {"todo": ["c2"], "done": ["c1", "c3"]}
    # Original untouched (move returns a fresh board).
    assert BOARD["columns"][0]["cards"][0]["id"] == "c1"
    # Reorder within a column; index clamps past the end.
    reordered = move_card(BOARD, "c2", "todo", 0)
    assert [c["id"] for c in reordered["columns"][0]["cards"]] == ["c2", "c1"]
    appended = move_card(BOARD, "c3", "todo")
    assert appended["columns"][0]["cards"][-1]["id"] == "c3"
    clamped = move_card(BOARD, "c3", "todo", 99)
    assert clamped["columns"][0]["cards"][-1]["id"] == "c3"
    with pytest.raises(KanbanError, match="unknown card"):
        move_card(BOARD, "ghost", "todo")
    with pytest.raises(KanbanError, match="unknown target column"):
        move_card(BOARD, "c1", "nope")


def test_render_html_escapes():
    out = render_kanban_html({
        "columns": [{"id": "a<x>", "title": "A & B", "cards": [
            {"id": "c1", "title": "<script>alert(1)</script>"}]}]})
    assert "<script>alert(1)</script>" not in out
    assert "&lt;script&gt;" in out and "A &amp; B" in out
    assert 'draggable="true"' in out and 'data-card-id="c1"' in out


FAKE_DOM = r"""
class FakeEl {
  constructor(tag) {
    this.tagName = tag.toUpperCase(); this.children = []; this.attrs = {};
    this.className = ""; this._text = ""; this.listeners = {};
    this.value = ""; this.checked = false;
  }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map(c => c.textContent).join(""); }
  appendChild(c) { this.children.push(c); return c; }
  setAttribute(k, v) { this.attrs[k] = String(v); if (k === "value") this.value = String(v); }
  getAttribute(k) { return this.attrs[k]; }
  addEventListener(t, f) { (this.listeners[t] ||= []).push(f); }
  removeEventListener(t, f) { this.listeners[t] = (this.listeners[t] || []).filter(x => x !== f); }
  dispatch(t, ev = {}) { (this.listeners[t] || []).forEach(f => f({ type: t, preventDefault() {}, ...ev })); }
}
class FakeText { constructor(t) { this._text = String(t); } get textContent() { return this._text; } }
globalThis.document = {
  createElement: (t) => new FakeEl(t),
  createTextNode: (t) => new FakeText(t),
};
"""

JS_SCRIPT = r"""
const assert = require("node:assert");
const board = {
  columns: [
    { id: "todo", title: "To Do", cards: [
      { id: "c1", title: "Write spec" }, { id: "c2", title: "Build it" } ] },
    { id: "done", title: "Done", cards: [ { id: "c3", title: "Ship it" } ] },
  ],
};

// Pure move logic (mirrors the Python move_card).
const moved = __kanbanApplyMove(board, "c1", "done", 0);
assert.deepStrictEqual(moved.board.columns[0].cards.map(c => c.id), ["c2"]);
assert.deepStrictEqual(moved.board.columns[1].cards.map(c => c.id), ["c1", "c3"]);
assert.strictEqual(moved.fromCol, "todo");
assert.strictEqual(board.columns[0].cards.length, 2); // input untouched
assert.throws(() => __kanbanApplyMove(board, "ghost", "done", 0), /unknown card/);

// Component render + simulated drag-drop into the done column.
const moves = [];
const sig = signal(JSON.parse(JSON.stringify(board)));
const root = WhisperUI.kanban({
  signal: sig,
  onMove: (cardId, from, to, index) => moves.push([cardId, from, to, index]),
});
function colEl(rootEl, colId) {
  const boardEl = rootEl.children[0];
  return boardEl.children.find(el => el.attrs["data-col-id"] === colId);
}
let doneCol = colEl(root, "done");
assert.ok(doneCol.textContent.includes("Ship it"));
const dt = { _data: {}, setData(k, v) { this._data[k] = v; },
             getData(k) { return this._data[k]; } };
const todoCol = colEl(root, "todo");
const cardC2 = todoCol.children.slice(1).find(el => el.attrs["data-card-id"] === "c2");
cardC2.dispatch("dragstart", { dataTransfer: dt });
assert.strictEqual(dt._data["text/plain"], "c2");
doneCol.dispatch("drop", { dataTransfer: dt });
assert.deepStrictEqual(moves, [["c2", "todo", "done", 1]]);
const after = sig.get();
assert.deepStrictEqual(after.columns[0].cards.map(c => c.id), ["c1"]);
assert.deepStrictEqual(after.columns[1].cards.map(c => c.id), ["c3", "c2"]);

// Modeless (no signal) kanban still renders and moves locally.
const plain = WhisperUI.kanban({ board });
assert.ok(plain.textContent.includes("Write spec"));

console.log("KANBAN OK");
"""


@needs_node
def test_kanban_js_component_under_node(tmp_path):
    source = FAKE_DOM + with_kanban("console.log('kanban loaded');\n")
    target = tmp_path / "kanban.js"
    target.write_text(source + JS_SCRIPT, encoding="utf-8")
    proc = subprocess.run([NODE, str(target)], capture_output=True, text=True,
                          timeout=60, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr
    assert "KANBAN OK" in proc.stdout


def test_with_kanban_idempotent_and_helpers():
    once = with_kanban("console.log(1);\n")
    assert "__WHISPER_UI_KANBAN__" in once
    assert "__WHISPER_UI_CONTROLS__" in once  # controls pulled in first
    assert "__WHISPER_REACTIVE_RUNTIME__" in once
    assert with_kanban(once) == once
    assert kanban_js().startswith("// __WHISPER_UI_KANBAN__")
    with pytest.raises(KanbanError):
        with_kanban(42)  # type: ignore[arg-type]


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: move semantics shared Python/JS; drag-drop re-renders with onMove")
        print("WHISP-548 PASS: drag-and-drop Kanban / sortable list component (`ui.kanban`)")
    raise SystemExit(rc)
