(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperPanelLayout = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  class LayoutError extends Error {
    constructor(code, message) {
      super(code + ": " + message);
      this.name = "LayoutError";
      this.code = code;
    }
  }

  const SPLIT = "split";
  const PANE = "pane";

  function isFiniteNumber(value) {
    return typeof value === "number" && Number.isFinite(value);
  }

  function clamp(value, lo, hi) {
    return Math.min(Math.max(value, lo), hi);
  }

  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  /**
   * A nested, splittable IDE layout (explorer | editor/terminal | diagnostics).
   *
   * Sizes are pixels held by the *parent split* (index aligned with its children), so a split's
   * total is invariant: resizing only moves space between two neighbours, never creates it.
   * Collapsed panes keep their last size aside and occupy 0 px until expanded.
   */
  class PanelLayout {
    constructor(options) {
      const opts = options || {};
      this.width = isFiniteNumber(opts.width) ? opts.width : 1440;
      this.height = isFiniteNumber(opts.height) ? opts.height : 900;
      this.onChange = typeof opts.onChange === "function" ? opts.onChange : null;
      this._panes = new Map();
      this._splits = new Map();
      this._seq = 0;
      this.root = null;
      if (opts.root) {
        this.root = this._install(opts.root);
      }
    }

    // ------------------------------------------------------------------ construction
    _nextId(prefix) {
      this._seq += 1;
      return prefix + "-" + this._seq;
    }

    _install(node) {
      if (!node || typeof node !== "object") {
        throw new LayoutError("BAD_NODE", "layout node must be an object");
      }
      if (node.type === PANE) {
        const id = node.id || this._nextId("pane");
        if (this._panes.has(id)) {
          throw new LayoutError("DUPLICATE_ID", "pane id " + id + " is already used");
        }
        const minSize = isFiniteNumber(node.minSize) ? node.minSize : 0;
        if (minSize < 0) {
          throw new LayoutError("BAD_SIZE", "minSize must be >= 0 for pane " + id);
        }
        const pane = {
          type: PANE,
          id: id,
          title: node.title || id,
          kind: node.kind || "generic",
          minSize: minSize,
          maxSize: isFiniteNumber(node.maxSize) ? node.maxSize : null,
          collapsed: node.collapsed === true,
          restoreSize: isFiniteNumber(node.restoreSize) ? node.restoreSize : 0,
        };
        this._panes.set(id, pane);
        return pane;
      }
      if (node.type === SPLIT) {
        const direction = node.direction === "column" ? "column" : node.direction === "row" ? "row" : null;
        if (!direction) {
          throw new LayoutError("BAD_SPLIT", "split direction must be 'row' or 'column'");
        }
        if (!Array.isArray(node.children) || node.children.length === 0) {
          throw new LayoutError("BAD_SPLIT", "a split needs at least one child");
        }
        const children = node.children.map((child) => this._install(child));
        let sizes;
        if (Array.isArray(node.sizes) && node.sizes.length === children.length) {
          sizes = node.sizes.map((size) => {
            if (!isFiniteNumber(size) || size < 0) {
              throw new LayoutError("BAD_SIZE", "split sizes must be non-negative numbers");
            }
            return size;
          });
        } else {
          const extent = direction === "row" ? this.width : this.height;
          const each = Math.floor(extent / children.length);
          sizes = children.map(() => each);
        }
        const split = {
          type: SPLIT,
          id: node.id || this._nextId("split"),
          direction: direction,
          children: children,
          sizes: sizes,
        };
        this._splits.set(split.id, split);
        return split;
      }
      throw new LayoutError("BAD_NODE", "node type must be 'pane' or 'split', got " + node.type);
    }

    _emit(event) {
      if (this.onChange) {
        this.onChange(event);
      }
    }

    // ------------------------------------------------------------------ queries
    getPane(id) {
      return this._panes.get(id) || null;
    }

    getSplit(id) {
      return this._splits.get(id) || null;
    }

    panes() {
      return Array.from(this._panes.values());
    }

    splits() {
      return Array.from(this._splits.values());
    }

    /** Parent split and child index of a pane, or null when unknown. */
    locate(paneId) {
      for (const split of this._splits.values()) {
        const index = split.children.findIndex((child) => child.type === PANE && child.id === paneId);
        if (index >= 0) {
          return { split: split, index: index };
        }
      }
      return null;
    }

    sizeOf(paneId) {
      const at = this.locate(paneId);
      if (at) {
        return at.split.sizes[at.index];
      }
      const pane = this._panes.get(paneId);
      if (!pane) {
        throw new LayoutError("UNKNOWN_PANE", "no pane " + paneId);
      }
      if (!this.root || this.root.type !== PANE || this.root.id !== paneId) {
        throw new LayoutError("BAD_SPLIT", "pane " + paneId + " has no parent split");
      }
      return this.width;                       // a lone root pane fills the container
    }

    totalOf(splitId) {
      const split = this.getSplit(splitId);
      if (!split) {
        throw new LayoutError("UNKNOWN_SPLIT", "no split " + splitId);
      }
      return split.sizes.reduce((sum, value) => sum + value, 0);
    }

    // ------------------------------------------------------------------ resizing
    _checkHandle(splitId, index) {
      const split = this.getSplit(splitId);
      if (!split) {
        throw new LayoutError("UNKNOWN_SPLIT", "no split " + splitId);
      }
      if (!Number.isInteger(index) || index < 0 || index >= split.children.length - 1) {
        throw new LayoutError("BAD_INDEX", "handle index " + index + " is not between two children of " + splitId);
      }
      return split;
    }

    /**
     * Drag the handle between children[index] and children[index+1] by delta pixels.
     * Returns the delta actually applied after min/max clamping (0 when a pane is collapsed).
     */
    resize(splitId, index, delta) {
      const split = this._checkHandle(splitId, index);
      if (!isFiniteNumber(delta)) {
        throw new LayoutError("BAD_SIZE", "resize delta must be a finite number");
      }
      const a = split.children[index];
      const b = split.children[index + 1];
      if (a.collapsed || b.collapsed) {
        return 0;
      }
      const sa = split.sizes[index];
      const sb = split.sizes[index + 1];
      const minA = a.minSize || 0;
      const minB = b.minSize || 0;
      let applied = delta;
      if (delta > 0) {
        applied = Math.min(delta, Math.max(0, sb - minB));
        if (a.maxSize !== null && a.maxSize !== undefined) {
          applied = Math.min(applied, Math.max(0, a.maxSize - sa));
        }
      } else if (delta < 0) {
        applied = Math.max(delta, -Math.max(0, sa - minA));
        if (b.maxSize !== null && b.maxSize !== undefined) {
          applied = Math.max(applied, -Math.max(0, b.maxSize - sb));
        }
      }
      split.sizes[index] = sa + applied;
      split.sizes[index + 1] = sb - applied;
      if (applied !== 0) {
        this._emit({ type: "resize", split: splitId, index: index, delta: applied });
      }
      return applied;
    }

    /** Set one pane's size, trading the difference with its siblings (clamped to their minimums). */
    setSize(paneId, size) {
      if (!isFiniteNumber(size) || size < 0) {
        throw new LayoutError("BAD_SIZE", "size must be a non-negative number");
      }
      const at = this.locate(paneId);
      if (!at) {
        throw new LayoutError("UNKNOWN_PANE", "no pane " + paneId);
      }
      const pane = this._panes.get(paneId);
      if (pane.collapsed) {
        throw new LayoutError("COLLAPSED", "pane " + paneId + " is collapsed; expand it first");
      }
      const split = at.split;
      const current = split.sizes[at.index];
      let target = Math.max(size, pane.minSize || 0);
      if (pane.maxSize !== null && pane.maxSize !== undefined) {
        target = Math.min(target, pane.maxSize);
      }
      let wanted = target - current;
      const others = split.children
        .map((child, index) => ({ child: child, index: index }))
        .filter((entry) => entry.index !== at.index && !entry.child.collapsed);
      if (others.length === 0) {
        throw new LayoutError("BAD_SPLIT", "split " + split.id + " has no other pane to take space from");
      }
      if (wanted > 0) {
        const spare = others.reduce(
          (sum, entry) => sum + Math.max(0, split.sizes[entry.index] - (entry.child.minSize || 0)),
          0
        );
        wanted = Math.min(wanted, spare);
      } else if (wanted < 0) {
        const room = others.reduce((sum, entry) => {
          if (entry.child.maxSize === null || entry.child.maxSize === undefined) {
            return sum + Infinity;
          }
          return sum + Math.max(0, entry.child.maxSize - split.sizes[entry.index]);
        }, 0);
        wanted = Math.max(wanted, -room);
      }
      split.sizes[at.index] = current + wanted;
      let remaining = -wanted;
      // take from / give to the nearest siblings first so the layout stays visually stable
      const ordered = others
        .map((entry) => ({ entry: entry, distance: Math.abs(entry.index - at.index) }))
        .sort((x, y) => x.distance - y.distance)
        .map((item) => item.entry);
      for (const entry of ordered) {
        if (remaining === 0) {
          break;
        }
        const before = split.sizes[entry.index];
        let after;
        if (remaining > 0) {
          after = Math.min(before + remaining, entry.child.maxSize === null || entry.child.maxSize === undefined
            ? Infinity
            : entry.child.maxSize);
        } else {
          after = Math.max(before + remaining, entry.child.minSize || 0);
        }
        split.sizes[entry.index] = after;
        remaining -= after - before;
      }
      this._emit({ type: "set-size", pane: paneId, size: split.sizes[at.index] });
      return split.sizes[at.index];
    }

    /** Keyboard resize: move the visible handle on the matching axis by ``step`` pixels. */
    nudge(paneId, direction, step) {
      const amount = isFiniteNumber(step) ? Math.abs(step) : 16;
      const at = this.locate(paneId);
      if (!at) {
        throw new LayoutError("UNKNOWN_PANE", "no pane " + paneId);
      }
      const split = at.split;
      const forward = direction === "right" || direction === "down";
      const backward = direction === "left" || direction === "up";
      if (!forward && !backward) {
        throw new LayoutError("BAD_DIRECTION", "direction must be left, right, up or down");
      }
      if (split.direction === "row" && (direction === "up" || direction === "down")) {
        return 0;
      }
      if (split.direction === "column" && (direction === "left" || direction === "right")) {
        return 0;
      }
      const index = at.index < split.children.length - 1 ? at.index : at.index - 1;
      if (index < 0) {
        return 0;
      }
      return this.resize(split.id, index, forward ? amount : -amount);
    }

    // ------------------------------------------------------------------ collapse / expand
    collapse(paneId) {
      const at = this.locate(paneId);
      if (!at) {
        throw new LayoutError("UNKNOWN_PANE", "no pane " + paneId);
      }
      const pane = this._panes.get(paneId);
      if (pane.collapsed) {
        return false;
      }
      const split = at.split;
      pane.restoreSize = split.sizes[at.index];
      pane.collapsed = true;
      const receiver = split.children.findIndex(
        (child, index) => index !== at.index && !child.collapsed
      );
      if (receiver >= 0) {
        split.sizes[receiver] += pane.restoreSize;
      }
      split.sizes[at.index] = 0;
      this._emit({ type: "collapse", pane: paneId });
      return true;
    }

    expand(paneId) {
      const at = this.locate(paneId);
      if (!at) {
        throw new LayoutError("UNKNOWN_PANE", "no pane " + paneId);
      }
      const pane = this._panes.get(paneId);
      if (!pane.collapsed) {
        return false;
      }
      const split = at.split;
      let wanted = Math.max(pane.restoreSize, pane.minSize || 0);
      const givers = split.children
        .map((child, index) => ({ child: child, index: index }))
        .filter((entry) => entry.index !== at.index && !entry.child.collapsed)
        .sort((x, y) => split.sizes[y.index] - split.sizes[x.index]);
      const available = givers.reduce(
        (sum, entry) => sum + Math.max(0, split.sizes[entry.index] - (entry.child.minSize || 0)),
        0
      );
      wanted = Math.min(wanted, available);
      let remaining = wanted;
      for (const entry of givers) {
        if (remaining <= 0) {
          break;
        }
        const give = Math.min(remaining, Math.max(0, split.sizes[entry.index] - (entry.child.minSize || 0)));
        split.sizes[entry.index] -= give;
        remaining -= give;
      }
      split.sizes[at.index] = wanted - remaining;
      pane.collapsed = false;
      this._emit({ type: "expand", pane: paneId });
      return true;
    }

    // ------------------------------------------------------------------ persistence
    serialize() {
      const dump = (node) => {
        if (node.type === PANE) {
          const pane = this._panes.get(node.id);
          return {
            type: PANE,
            id: pane.id,
            title: pane.title,
            kind: pane.kind,
            minSize: pane.minSize,
            maxSize: pane.maxSize,
            collapsed: pane.collapsed,
            restoreSize: pane.restoreSize,
          };
        }
        return {
          type: SPLIT,
          id: node.id,
          direction: node.direction,
          sizes: node.sizes.slice(),
          children: node.children.map(dump),
        };
      };
      return JSON.stringify({ version: 1, width: this.width, height: this.height, root: dump(this.root) });
    }

    static deserialize(json, options) {
      const parsed = typeof json === "string" ? JSON.parse(json) : json;
      if (!parsed || !parsed.root) {
        throw new LayoutError("BAD_NODE", "serialized layout has no root");
      }
      const opts = Object.assign({}, options || {}, { width: parsed.width, height: parsed.height });
      return new PanelLayout(Object.assign(opts, { root: parsed.root }));
    }

    // ------------------------------------------------------------------ rendering
    renderHTML() {
      const render = (node) => {
        if (node.type === PANE) {
          const pane = this._panes.get(node.id);
          const hidden = pane.collapsed ? " hidden" : "";
          const size = this.sizeOf(pane.id);
          return (
            '<section class="whisper-pane whisper-pane-' + escapeHtml(pane.kind) + hidden + '"' +
            ' data-pane="' + escapeHtml(pane.id) + '"' +
            ' style="flex: 0 0 ' + size + 'px">' +
            '<header class="whisper-pane-title">' + escapeHtml(pane.title) + "</header>" +
            '<div class="whisper-pane-body"></div>' +
            "</section>"
          );
        }
        const split = this.getSplit(node.id);
        const parts = [];
        split.children.forEach((child, index) => {
          if (index > 0) {
            parts.push(
              '<div class="whisper-resize-handle" role="separator" tabindex="0"' +
              ' aria-orientation="' + (split.direction === "row" ? "vertical" : "horizontal") + '"' +
              ' data-split="' + escapeHtml(split.id) + '" data-index="' + (index - 1) + '"></div>'
            );
          }
          parts.push(render(child));
        });
        return (
          '<div class="whisper-split whisper-split-' + split.direction + '"' +
          ' data-split="' + escapeHtml(split.id) + '" style="display:flex;flex-direction:' +
          (split.direction === "row" ? "row" : "column") + '">' +
          parts.join("") +
          "</div>"
        );
      };
      return (
        '<div class="whisper-ide-layout" style="width:' + this.width + "px;height:" + this.height +
        'px;display:flex">' + render(this.root) + "</div>"
      );
    }
  }

  /** The default Whisper IDE arrangement: explorer | editor over terminal | diagnostics. */
  function createIDELayout(options) {
    const opts = options || {};
    return new PanelLayout({
      width: isFiniteNumber(opts.width) ? opts.width : 1440,
      height: isFiniteNumber(opts.height) ? opts.height : 900,
      onChange: opts.onChange,
      root: {
        type: SPLIT,
        id: "root",
        direction: "row",
        sizes: [260, 860, 320],
        children: [
          { type: PANE, id: "explorer", title: "Explorer", kind: "explorer", minSize: 180, maxSize: 480 },
          {
            type: SPLIT,
            id: "center",
            direction: "column",
            sizes: [620, 280],
            children: [
              { type: PANE, id: "editor", title: "Editor", kind: "editor", minSize: 240 },
              { type: PANE, id: "terminal", title: "Terminal", kind: "terminal", minSize: 120, maxSize: 480 },
            ],
          },
          { type: PANE, id: "diagnostics", title: "Diagnostics", kind: "diagnostics", minSize: 200, maxSize: 520 },
        ],
      },
    });
  }

  return { PanelLayout, createIDELayout, LayoutError, PANE, SPLIT };
});
