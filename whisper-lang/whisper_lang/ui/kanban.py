"""WHISP-548: drag-and-drop Kanban / sortable list component (`ui.kanban`).

Board state is plain data — ``{"columns": [{"id", "title", "cards":
[{"id", "title"}]}]}`` — with one canonical move operation shared by
the Python model (:func:`move_card`) and the browser component:
remove the card from its column, then insert it at ``index`` in the
target column (index clamped to the target length after removal).
The JS ``WhisperUI.kanban`` renders columns/cards with HTML5 drag
events (dragstart/dragover/drop), keeps state in a signal when one is
supplied (moves emit a fresh board object), and reports every move
through ``onMove(card_id, from_col, to_col, index)``. Titles are
always inserted as text.
"""
from __future__ import annotations

import copy
import html

from whisper_lang.codegen.js_reactive import RUNTIME_MARKER, reactive_runtime_js


class KanbanError(ValueError):
    pass


# ---------------------------------------------------------------------------
# Python model
# ---------------------------------------------------------------------------

def normalize_board(board: dict) -> dict:
    """Validate + deep-copy a board mapping into canonical shape."""
    if not isinstance(board, dict) or "columns" not in board:
        raise KanbanError("board must be a mapping with a 'columns' list")
    columns_in = board["columns"]
    if not isinstance(columns_in, (list, tuple)):
        raise KanbanError("board['columns'] must be a list")
    columns, seen_cols, seen_cards = [], set(), set()
    for col in columns_in:
        if not isinstance(col, dict) or "id" not in col:
            raise KanbanError(f"each column needs an 'id', got {col!r}")
        col_id = str(col["id"])
        if not col_id:
            raise KanbanError("column id must be non-empty")
        if col_id in seen_cols:
            raise KanbanError(f"duplicate column id {col_id!r}")
        seen_cols.add(col_id)
        cards = []
        for card in col.get("cards", ()):
            if not isinstance(card, dict) or "id" not in card or "title" not in card:
                raise KanbanError(f"each card needs 'id' and 'title', got {card!r}")
            card_id = str(card["id"])
            if card_id in seen_cards:
                raise KanbanError(f"duplicate card id {card_id!r}")
            seen_cards.add(card_id)
            cards.append({"id": card_id, "title": str(card["title"])})
        columns.append({"id": col_id,
                        "title": str(col.get("title", col_id)),
                        "cards": cards})
    return {"columns": columns}


def find_card(board: dict, card_id: str) -> tuple[str, int] | None:
    """(column_id, index) of a card, or None."""
    for col in board["columns"]:
        for idx, card in enumerate(col["cards"]):
            if card["id"] == str(card_id):
                return col["id"], idx
    return None


def move_card(board: dict, card_id: str, to_column: str,
              index: int | None = None) -> dict:
    """Return a new board with ``card_id`` moved (index clamped)."""
    state = normalize_board(board)
    located = find_card(state, card_id)
    if located is None:
        raise KanbanError(f"unknown card {card_id!r}")
    from_col, from_idx = located
    target = next((c for c in state["columns"] if c["id"] == str(to_column)), None)
    if target is None:
        raise KanbanError(f"unknown target column {to_column!r}")
    card = next(c for c in state["columns"] if c["id"] == from_col)["cards"].pop(from_idx)
    if index is None:
        target["cards"].append(card)
    else:
        clamped = max(0, min(int(index), len(target["cards"])))
        target["cards"].insert(clamped, card)
    return state


def render_kanban_html(board: dict) -> str:
    """Server-rendered kanban markup (escaped, draggable cards)."""
    state = normalize_board(board)
    cols = []
    for col in state["columns"]:
        cards = "".join(
            f'<div class="ui-card" draggable="true" '
            f'data-card-id="{html.escape(card["id"], quote=True)}">'
            f'{html.escape(card["title"])}</div>'
            for card in col["cards"])
        cols.append(
            f'<section class="ui-kanban-col" data-col-id="{html.escape(col["id"], quote=True)}">'
            f'<h3>{html.escape(col["title"])}</h3>{cards}</section>')
    return '<div class="ui-kanban">' + "".join(cols) + "</div>"


# ---------------------------------------------------------------------------
# JS component (WhisperUI.kanban) on the WHISP-528 reactive runtime
# ---------------------------------------------------------------------------

KANBAN_MARKER = "__WHISPER_UI_KANBAN__"

KANBAN_JS = r"""// __WHISPER_UI_KANBAN__ — Whisper UI kanban / sortable list (WHISP-548).
function __kanbanApplyMove(state, cardId, toColId, toIndex) {
  const next = JSON.parse(JSON.stringify(state));
  let card = null, fromCol = null, fromIndex = -1;
  for (const col of next.columns) {
    const idx = col.cards.findIndex(c => c.id === cardId);
    if (idx >= 0) { fromCol = col.id; fromIndex = idx; card = col.cards.splice(idx, 1)[0]; break; }
  }
  if (!card) throw new Error("kanban: unknown card " + cardId);
  const target = next.columns.find(c => c.id === toColId);
  if (!target) throw new Error("kanban: unknown column " + toColId);
  let index = (toIndex === null || toIndex === undefined) ? target.cards.length : toIndex;
  index = Math.max(0, Math.min(index, target.cards.length));
  target.cards.splice(index, 0, card);
  return { board: next, fromCol, fromIndex, toIndex: index };
}

WhisperUI.kanban = function (opts = {}) {
  const sig = opts.signal || null;
  if (!sig && !opts.board) throw new Error("ui.kanban needs a board or a signal (opts.board / opts.signal)");
  let state = JSON.parse(JSON.stringify(sig ? sig.get() : opts.board));
  let dragCardId = null;

  function render() {
    const cols = state.columns.map((col) => {
      const cardEls = col.cards.map((card) => {
        const el = h("div", {
          className: "ui-card", draggable: "true",
          "data-card-id": card.id,
        }, String(card.title));
        on(el, "dragstart", (ev) => {
          dragCardId = card.id;
          if (ev.dataTransfer) {
            ev.dataTransfer.setData("text/plain", card.id);
            ev.dataTransfer.effectAllowed = "move";
          }
        });
        on(el, "dragend", () => { dragCardId = null; });
        on(el, "dragover", (ev) => {
          ev.preventDefault();
          ev._targetCardIndex = col.cards.findIndex(c => c.id === card.id);
        });
        return el;
      });
      const section = h("section", {
        className: "ui-kanban-col", "data-col-id": col.id,
      }, h("h3", {}, String(col.title)), ...cardEls);
      on(section, "dragover", (ev) => {
        ev.preventDefault();
        if (ev.dataTransfer) ev.dataTransfer.dropEffect = "move";
      });
      on(section, "drop", (ev) => {
        ev.preventDefault();
        const id = (ev.dataTransfer && ev.dataTransfer.getData("text/plain")) || dragCardId;
        if (!id) return;
        let index = null;
        const target = ev._targetCardIndex;
        if (typeof target === "number") index = target;
        doMove(id, col.id, index);
      });
      return section;
    });
    return h("div", { className: "ui-kanban" }, ...cols);
  }

  function doMove(cardId, toColId, index) {
    const result = __kanbanApplyMove(state, cardId, toColId, index);
    state = result.board;
    if (sig) sig.set(JSON.parse(JSON.stringify(state)));
    if (opts.onMove) opts.onMove(cardId, result.fromCol, toColId, result.toIndex);
    rerender();
  }

  const root = h("div", { className: "ui-kanban-root" });
  function rerender() {
    root.textContent = "";
    root.appendChild(render());
  }
  if (sig) {
    effect(() => { state = JSON.parse(JSON.stringify(sig.get())); rerender(); });
  } else {
    rerender();
  }
  return root;
};
"""


def kanban_js() -> str:
    return KANBAN_JS


def with_kanban(compiled_js: str) -> str:
    """Prepend reactive runtime + kanban JS to compiled JS (once)."""
    if not isinstance(compiled_js, str):
        raise KanbanError(f"compiled JS must be str, got {type(compiled_js).__name__}")
    if KANBAN_MARKER in compiled_js:
        return compiled_js
    from whisper_lang.ui.controls import CONTROLS_MARKER, controls_js
    base = compiled_js if RUNTIME_MARKER in compiled_js \
        else reactive_runtime_js() + "\n"
    if CONTROLS_MARKER not in base:
        base += controls_js() + "\n"
    return base + KANBAN_JS + "\n" + compiled_js


__all__ = [
    "KanbanError", "normalize_board", "find_card", "move_card",
    "render_kanban_html", "KANBAN_JS", "KANBAN_MARKER", "kanban_js",
    "with_kanban",
]
