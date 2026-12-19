// WHISP-721: Visual Studio-style drag-and-drop UI canvas & layout grid.
// Framework-free ES2022. Pure state core (snap/move/nest/undo) plus a DOM
// layer (pointer drag with snap-to-grid, click selection, SE resize
// handle). Dual-use: browser <script> global `VisualDesigner`, and
// CommonJS `module.exports` for node tests.
const VisualDesigner = (() => {
  "use strict";

  // ---------------------------------------------------------------- state
  let _nextId = 1;

  function createNode(type, opts = {}) {
    const id = opts.id || `node-${_nextId++}`;
    return {
      id: String(id),
      type: String(type || "div"),
      x: opts.x || 0,
      y: opts.y || 0,
      w: opts.w || 120,
      h: opts.h || 40,
      props: { ...(opts.props || {}) },
      children: (opts.children || []).map((c) => (typeof c === "string"
        ? { id: `${id}-text`, type: "#text", text: c, x: 0, y: 0, w: 0, h: 0, props: {}, children: [] }
        : c)),
    };
  }

  function createCanvas(width = 960, height = 600) {
    return { id: "canvas", type: "canvas", x: 0, y: 0, w: width, h: height,
             props: {}, children: [] };
  }

  function snapValue(value, grid) {
    if (!grid || grid <= 0) return value;
    return Math.round(value / grid) * grid;
  }

  function findNode(root, id) {
    if (!root || root.id === id) return root || null;
    for (const child of root.children || []) {
      const hit = findNode(child, id);
      if (hit) return hit;
    }
    return null;
  }

  function findParent(root, id) {
    for (const child of root.children || []) {
      if (child.id === id) return root;
      const hit = findParent(child, id);
      if (hit) return hit;
    }
    return null;
  }

  function isDescendant(root, ancestorId, nodeId) {
    const node = findNode(root, ancestorId);
    if (!node) return false;
    return !!findNode(node, nodeId);
  }

  function containsPoint(node, x, y) {
    return x >= node.x && x < node.x + node.w && y >= node.y && y < node.y + node.h;
  }

  // Deepest node (by tree depth) containing the point; canvas is depth 0.
  function hitTest(root, x, y) {
    let best = null, bestDepth = -1;
    (function walk(node, depth) {
      if (node.type !== "#text" && containsPoint(node, x, y) && depth >= bestDepth) {
        best = node; bestDepth = depth;
      }
      for (const child of node.children || []) walk(child, depth + 1);
    })(root, 0);
    return best;
  }

  // Drop target for a dragged node: deepest container under the point
  // that is not the dragged node itself or inside its subtree.
  function findDropTarget(root, draggedId, x, y) {
    const dragged = findNode(root, draggedId);
    if (!dragged) throw new Error(`unknown node ${draggedId}`);
    let best = null, bestDepth = -1;
    (function walk(node, depth) {
      if (node.id === dragged.id || findNode(dragged, node.id)) return; // self/descendant: skip subtree
      if (node.type !== "#text" && containsPoint(node, x, y) && depth >= bestDepth) {
        best = node; bestDepth = depth;
      }
      for (const child of node.children || []) walk(child, depth + 1);
    })(root, 0);
    if (!best) throw new Error("no droppable container under point");
    const index = best.children.findIndex(
      (c) => c.type !== "#text" && y < c.y + c.h / 2);
    return { parentId: best.id, index: index < 0 ? best.children.length : index };
  }

  // ---------------------------------------------------------------- history
  class UndoStack {
    constructor(limit = 100) {
      this.limit = limit;
      this.past = [];
      this.future = [];
      this.current = null;
    }
    reset(state) {
      this.current = JSON.stringify(state);
      this.past = [];
      this.future = [];
    }
    push(state) {
      const snap = JSON.stringify(state);
      if (snap === this.current) return;
      if (this.current !== null) this.past.push(this.current);
      if (this.past.length > this.limit) this.past.shift();
      this.current = snap;
      this.future = [];
    }
    get canUndo() { return this.past.length > 0; }
    get canRedo() { return this.future.length > 0; }
    undo() {
      if (!this.canUndo) return null;
      this.future.push(this.current);
      this.current = this.past.pop();
      return JSON.parse(this.current);
    }
    redo() {
      if (!this.canRedo) return null;
      this.past.push(this.current);
      this.current = this.future.pop();
      return JSON.parse(this.current);
    }
  }

  // ---------------------------------------------------------------- mutations
  function moveNode(root, id, x, y, { grid = 0, snap = true } = {}) {
    const node = findNode(root, id);
    if (!node) throw new Error(`unknown node ${id}`);
    node.x = snap ? snapValue(x, grid) : x;
    node.y = snap ? snapValue(y, grid) : y;
    return node;
  }

  function resizeNode(root, id, w, h, { grid = 0, snap = true, minW = 20, minH = 20 } = {}) {
    const node = findNode(root, id);
    if (!node) throw new Error(`unknown node ${id}`);
    node.w = Math.max(minW, snap ? snapValue(w, grid) : w);
    node.h = Math.max(minH, snap ? snapValue(h, grid) : h);
    return node;
  }

  // Reparent `id` under `toParentId` at `index` (clamped). Cycle-safe:
  // dropping a node into itself or its own subtree is an error.
  function moveNodeTo(root, id, toParentId, index) {
    const node = findNode(root, id);
    const target = findNode(root, toParentId);
    if (!node) throw new Error(`unknown node ${id}`);
    if (!target) throw new Error(`unknown target parent ${toParentId}`);
    if (node.id === toParentId || isDescendant(root, node.id, toParentId)) {
      throw new Error("cannot nest a node inside itself or its descendant");
    }
    const parent = findParent(root, id);
    if (!parent) throw new Error(`node ${id} has no parent (is it the root?)`);
    parent.children.splice(parent.children.indexOf(node), 1);
    let idx = (index === null || index === undefined)
      ? target.children.length : index;
    idx = Math.max(0, Math.min(idx, target.children.length));
    target.children.splice(idx, 0, node);
    return { node, fromId: parent.id, toId: toParentId, index: idx };
  }

  function removeNode(root, id) {
    const parent = findParent(root, id);
    if (!parent) return false;
    parent.children.splice(parent.children.indexOf(findNode(root, id)), 1);
    return true;
  }

  // ---------------------------------------------------------------- DOM layer
  function initDesigner(container, opts = {}) {
    const grid = opts.grid ?? 10;
    const onChange = opts.onChange || null;
    const history = new UndoStack(opts.historyLimit ?? 100);
    let state = opts.initial ? JSON.parse(JSON.stringify(opts.initial)) : createCanvas();
    history.reset(state);
    let selectedId = null;

    const canvasEl = document.createElement("div");
    canvasEl.className = "vd-canvas";
    canvasEl.style.position = "relative";
    canvasEl.style.width = `${state.w}px`;
    canvasEl.style.height = `${state.h}px`;
    container.appendChild(canvasEl);

    function findEl(id) {
      return canvasEl.querySelector(`[data-node-id="${id}"]`);
    }

    function render() {
      canvasEl.textContent = "";
      const draw = (node, parentEl) => {
        for (const child of node.children) {
          if (child.type === "#text") {
            parentEl.appendChild(document.createTextNode(child.text || ""));
            continue;
          }
          const el = document.createElement("div");
          el.className = "vd-node" + (child.id === selectedId ? " vd-selected" : "");
          el.setAttribute("data-node-id", child.id);
          el.setAttribute("data-node-type", child.type);
          el.style.position = "absolute";
          el.style.left = `${child.x}px`;
          el.style.top = `${child.y}px`;
          el.style.width = `${child.w}px`;
          el.style.height = `${child.h}px`;
          if (child.props && child.props.label) {
            el.appendChild(document.createTextNode(String(child.props.label)));
          }
          const handle = document.createElement("div");
          handle.className = "vd-resize-handle";
          handle.setAttribute("data-resize-handle", child.id);
          el.appendChild(handle);
          parentEl.appendChild(el);
          el.addEventListener("pointerdown", (ev) => startDrag(ev, child, el, false));
          handle.addEventListener("pointerdown", (ev) => {
            ev.stopPropagation();
            startDrag(ev, child, el, true);
          });
          el.addEventListener("click", (ev) => {
            ev.stopPropagation();
            select(child.id);
          });
          draw(child, el);
        }
      };
      draw(state, canvasEl);
    }

    function select(id) {
      selectedId = id;
      render();
    }

    function commit() {
      history.push(state);
      if (onChange) onChange(JSON.parse(JSON.stringify(state)));
    }

    function startDrag(ev, node, el, isResize) {
      ev.preventDefault();
      select(node.id);
      const startX = ev.clientX, startY = ev.clientY;
      const orig = { x: node.x, y: node.y, w: node.w, h: node.h };
      const move = (mv) => {
        const dx = mv.clientX - startX, dy = mv.clientY - startY;
        if (isResize) {
          resizeNode(state, node.id, orig.w + dx, orig.h + dy, { grid });
          el.style.width = `${node.w}px`;
          el.style.height = `${node.h}px`;
        } else {
          moveNode(state, node.id, orig.x + dx, orig.y + dy, { grid });
          el.style.left = `${node.x}px`;
          el.style.top = `${node.y}px`;
        }
      };
      const up = (uv) => {
        document.removeEventListener("pointermove", move);
        document.removeEventListener("pointerup", up);
        let rx = uv.clientX, ry = uv.clientY;
        const rect = canvasEl.getBoundingClientRect
          ? canvasEl.getBoundingClientRect() : { left: 0, top: 0 };
        rx -= rect.left; ry -= rect.top;
        if (!isResize) {
          try {
            const target = findDropTarget(state, node.id, rx, ry);
            if (target.parentId !== findParent(state, node.id)?.id) {
              moveNodeTo(state, node.id, target.parentId, target.index);
            }
          } catch (e) { /* dropped outside any container: keep snapped position */ }
        }
        render();
        commit();
      };
      document.addEventListener("pointermove", move);
      document.addEventListener("pointerup", up);
    }

    canvasEl.addEventListener("pointerdown", () => select(null));
    render();

    return {
      getState: () => JSON.parse(JSON.stringify(state)),
      setState: (next) => { state = JSON.parse(JSON.stringify(next)); history.push(state); render(); },
      select,
      getSelectedId: () => selectedId,
      undo: () => { const s = history.undo(); if (s) { state = s; render(); if (onChange) onChange(JSON.parse(JSON.stringify(state))); } return s; },
      redo: () => { const s = history.redo(); if (s) { state = s; render(); if (onChange) onChange(JSON.parse(JSON.stringify(state))); } return s; },
      canUndo: () => history.canUndo,
      canRedo: () => history.canRedo,
      canvasEl,
      history,
      moveNode: (id, x, y) => { moveNode(state, id, x, y, { grid }); render(); commit(); },
      resizeNode: (id, w, h) => { resizeNode(state, id, w, h, { grid }); render(); commit(); },
    };
  }

  return {
    createNode, createCanvas, snapValue, findNode, findParent, isDescendant,
    containsPoint, hitTest, findDropTarget, UndoStack,
    moveNode, resizeNode, moveNodeTo, removeNode, initDesigner,
  };
})();

if (typeof module !== "undefined" && module.exports) {
  module.exports = VisualDesigner;
}
