(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperCallStack = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  class DebugError extends Error {
    constructor(code, message) {
      super(code + ": " + message);
      this.name = "DebugError";
      this.code = code;
    }
  }

  // ``home`` is the first row of the list (frame 0, the innermost call); ``end`` is the last row.
  const KEY_ACTIONS = {
    up: "up",
    down: "down",
    home: "bottom",
    end: "top",
    enter: "activate",
  };

  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function isInt(value) {
    return typeof value === "number" && Number.isInteger(value);
  }

  function basename(path) {
    const clean = String(path || "").replace(/\\/g, "/");
    const parts = clean.split("/");
    return parts[parts.length - 1] || "";
  }

  function normaliseFrame(raw, index) {
    if (!raw || typeof raw !== "object") {
      throw new DebugError("BAD_FRAME", "frame " + index + " is not an object");
    }
    const source = raw.source || {};
    const path = source.path || raw.path || raw.file;
    if (!path || typeof path !== "string") {
      throw new DebugError("BAD_FRAME", "frame " + index + " has no source path");
    }
    const line = raw.line;
    if (!isInt(line) || line < 1) {
      throw new DebugError("BAD_FRAME", "frame " + index + " has an invalid line " + raw.line);
    }
    const column = raw.column === undefined || raw.column === null ? 1 : raw.column;
    if (!isInt(column) || column < 1) {
      throw new DebugError("BAD_FRAME", "frame " + index + " has an invalid column " + raw.column);
    }
    return Object.freeze({
      id: raw.id === undefined || raw.id === null ? index : raw.id,
      index: index,
      name: typeof raw.name === "string" && raw.name.length > 0 ? raw.name : "<anonymous>",
      path: path,
      file: basename(path),
      line: line,
      column: column,
      endLine: isInt(raw.endLine) ? raw.endLine : null,
      locals: raw.locals && typeof raw.locals === "object" ? Object.freeze(Object.assign({}, raw.locals)) : null,
      library: Boolean(raw.library),
    });
  }

  /**
   * Interactive navigator over a paused debugger's call stack.
   *
   * Frames come from a Debug Adapter Protocol ``stackTrace`` response (``{stackFrames: [...]}``) or a
   * plain array.  Selection is index based, the list is 0-based with frame 0 the innermost call, and
   * every mutation reports which frame the editor should show.  Moving past either end is a no-op
   * (it never throws and never wraps), so keyboard repeat cannot jump the selection.
   */
  class CallStackNavigator {
    constructor(options) {
      const opts = options || {};
      this.onSelect = typeof opts.onSelect === "function" ? opts.onSelect : null;
      this.onChange = typeof opts.onChange === "function" ? opts.onChange : null;
      this._frames = [];
      this.selectedIndex = 0;
      this._collapsed = new Set();
      this._source = null;
      if (opts.frames) {
        this.load(opts.frames);
      }
    }

    // ------------------------------------------------------------------ loading
    load(payload) {
      const raw = Array.isArray(payload)
        ? payload
        : payload && Array.isArray(payload.stackFrames)
        ? payload.stackFrames
        : null;
      if (!raw) {
        throw new DebugError("BAD_FRAME", "load() needs an array or a {stackFrames} response");
      }
      const frames = raw.map(normaliseFrame);
      const seen = new Set();
      for (const frame of frames) {
        if (seen.has(frame.id)) {
          throw new DebugError("BAD_FRAME", "duplicate frame id " + frame.id);
        }
        seen.add(frame.id);
      }
      this._frames = frames;
      this.selectedIndex = 0;
      this._collapsed = new Set();
      this._emitSelection();
      this._emitChange({ type: "load", count: frames.length });
      return this.frameCount;
    }

    get frameCount() {
      return this._frames.length;
    }

    get frames() {
      return this._frames.slice();
    }

    getAll() {
      return this._frames.slice();
    }

    _requireFrame(index) {
      if (!isInt(index) || index < 0 || index >= this._frames.length) {
        throw new DebugError("BAD_INDEX", "frame index " + index + " is outside 0.." + (this._frames.length - 1));
      }
      return this._frames[index];
    }

    _emitSelection() {
      const frame = this._frames[this.selectedIndex] || null;
      if (this.onSelect) {
        this.onSelect(frame, this.selectedIndex);
      }
      return frame;
    }

    _emitChange(event) {
      if (this.onChange) {
        this.onChange(event);
      }
    }

    // ------------------------------------------------------------------ selection
    select(index) {
      this._requireFrame(index);
      if (index === this.selectedIndex) {
        return this._frames[index];
      }
      this.selectedIndex = index;
      const frame = this._emitSelection();
      this._emitChange({ type: "select", index: index, frameId: frame.id });
      return frame;
    }

    selectFrameById(id) {
      const index = this._frames.findIndex((frame) => frame.id === id);
      if (index < 0) {
        throw new DebugError("BAD_FRAME", "no frame with id " + id);
      }
      return this.select(index);
    }

    current() {
      return this._frames[this.selectedIndex] || null;
    }

    /** Move one frame up (outwards, towards main). Returns the new index, or null at the top. */
    up() {
      if (this.selectedIndex >= this._frames.length - 1) {
        return null;
      }
      this.select(this.selectedIndex + 1);
      return this.selectedIndex;
    }

    /** Move one frame down (inwards, towards the faulting call). Returns the new index, or null. */
    down() {
      if (this.selectedIndex <= 0) {
        return null;
      }
      this.select(this.selectedIndex - 1);
      return this.selectedIndex;
    }

    top() {
      return this.select(this._frames.length - 1);
    }

    bottom() {
      return this.select(0);
    }

    /** Keyboard handler for the frame list; ``enter`` re-emits the selection for the editor. */
    key(action) {
      if (typeof action !== "string") {
        throw new DebugError("BAD_ACTION", "key action must be a string");
      }
      const mapped = KEY_ACTIONS[action] || action;
      switch (mapped) {
        case "up":
          return this.up();
        case "down":
          return this.down();
        case "top":
          this.top();
          return this.selectedIndex;
        case "bottom":
          this.bottom();
          return this.selectedIndex;
        case "activate":
          this._emitChange({ type: "activate", index: this.selectedIndex, frameId: this.current().id });
          return this.selectedIndex;
        default:
          throw new DebugError("BAD_ACTION", "unknown key action " + action);
      }
    }

    // ------------------------------------------------------------------ editor bridge
    toEditorLocation() {
      const frame = this.current();
      if (!frame) {
        throw new DebugError("EMPTY_STACK", "the call stack is empty");
      }
      return {
        path: frame.path,
        line: frame.line,
        column: frame.column,
        endLine: frame.endLine,
        frameId: frame.id,
      };
    }

    breadcrumb(separator) {
      const sep = separator === undefined ? " <- " : String(separator);
      if (this._frames.length === 0) {
        return "";
      }
      const chain = [];
      for (let index = this.selectedIndex; index < this._frames.length; index += 1) {
        chain.push(this._frames[index].name);
      }
      return chain.join(sep);
    }

    /** ``main.wh:12:5 in handler`` — the label shown in the frame list. */
    label(index) {
      const frame = this._requireFrame(index);
      return frame.file + ":" + frame.line + ":" + frame.column + " in " + frame.name;
    }

    // ------------------------------------------------------------------ views
    /** Frames to render for a list ``size`` items tall, centred on the selection. */
    window(size) {
      if (!isInt(size) || size < 1) {
        throw new DebugError("BAD_SIZE", "window size must be a positive integer");
      }
      const total = this._frames.length;
      const span = Math.min(size, total);
      let start = this.selectedIndex - Math.floor(span / 2);
      start = Math.max(0, Math.min(start, total - span));
      return {
        start: start,
        end: start + span,
        selected: this.selectedIndex,
        frames: this._frames.slice(start, start + span),
        hasMoreAbove: start > 0,
        hasMoreBelow: start + span < total,
      };
    }

    /** A new navigator over the frames matching ``predicate`` (selection kept by frame id). */
    filter(predicate) {
      if (typeof predicate !== "function") {
        throw new DebugError("BAD_FRAME", "filter() needs a predicate function");
      }
      const kept = this._frames.filter((frame) => predicate(frame));
      const next = new CallStackNavigator({ onSelect: this.onSelect, onChange: this.onChange });
      next._frames = kept.map((frame, index) => Object.assign({}, frame, { index: index }));
      const previousId = this.current() ? this.current().id : null;
      const at = next._frames.findIndex((frame) => frame.id === previousId);
      next.selectedIndex = at >= 0 ? at : 0;
      next._emitSelection();
      next._emitChange({ type: "filter", count: next._frames.length });
      return next;
    }

    /** Mark recursion (consecutive frames of the same function in the same file) as collapsed. */
    collapseRecursions() {
      const runs = [];
      let start = 0;
      for (let index = 1; index <= this._frames.length; index += 1) {
        const previous = this._frames[index - 1];
        const frame = this._frames[index];
        const same = frame && frame.name === previous.name && frame.path === previous.path;
        if (!same) {
          if (index - start > 1) {
            runs.push({ start: start, count: index - start });
          }
          start = index;
        }
      }
      for (const run of runs) {
        for (let offset = 1; offset < run.count; offset += 1) {
          this._collapsed.add(this._frames[run.start + offset].id);
        }
      }
      this._emitChange({ type: "collapse-recursions", runs: runs.length });
      return runs.length;
    }

    toggleCollapsed(frameId) {
      const index = this._frames.findIndex((frame) => frame.id === frameId);
      if (index < 0) {
        throw new DebugError("BAD_FRAME", "no frame with id " + frameId);
      }
      if (this._collapsed.has(frameId)) {
        this._collapsed.delete(frameId);
        return false;
      }
      this._collapsed.add(frameId);
      return true;
    }

    isCollapsed(frameId) {
      return this._collapsed.has(frameId);
    }

    /** Frames actually shown: collapsed recursion tail rows are omitted. */
    visibleFrames() {
      const out = [];
      this._frames.forEach((frame, index) => {
        if (this._collapsed.has(frame.id) && index !== this.selectedIndex) {
          return;
        }
        out.push(Object.assign({}, frame, { collapsed: this._collapsed.has(frame.id) }));
      });
      return out;
    }

    // ------------------------------------------------------------------ persistence
    serialize() {
      return JSON.stringify({
        version: 1,
        selected: this.selectedIndex,
        collapsed: Array.from(this._collapsed),
        frames: this._frames.map((frame) => ({
          id: frame.id,
          name: frame.name,
          source: { path: frame.path },
          line: frame.line,
          column: frame.column,
          endLine: frame.endLine,
          library: frame.library,
        })),
      });
    }

    static deserialize(json, options) {
      const parsed = typeof json === "string" ? JSON.parse(json) : json;
      if (!parsed || !Array.isArray(parsed.frames)) {
        throw new DebugError("BAD_FRAME", "serialized call stack has no frames array");
      }
      const nav = new CallStackNavigator(options);
      nav.load(parsed.frames);
      if (isInt(parsed.selected) && parsed.selected >= 0 && parsed.selected < nav.frameCount) {
        nav.select(parsed.selected);
      }
      (parsed.collapsed || []).forEach((id) => nav._collapsed.add(id));
      return nav;
    }

    // ------------------------------------------------------------------ rendering
    renderHTML() {
      const rows = this.visibleFrames().map((frame) => {
        const selected = frame.index === this.selectedIndex;
        const depth = Math.min(frame.index, 8);
        return (
          '<li class="whisper-frame' + (selected ? " selected" : "") + '"' +
          ' role="option" aria-selected="' + (selected ? "true" : "false") + '"' +
          ' id="frame-' + escapeHtml(frame.id) + '"' +
          ' data-frame-id="' + escapeHtml(frame.id) + '" data-index="' + frame.index + '"' +
          ' style="padding-left:' + (depth * 12) + 'px">' +
          '<span class="whisper-frame-name">' + escapeHtml(frame.name) + "</span>" +
          '<span class="whisper-frame-loc">' + escapeHtml(frame.file) + ":" + frame.line + ":" + frame.column +
          "</span>" +
          (frame.collapsed ? '<span class="whisper-frame-recursion">…</span>' : "") +
          "</li>"
        );
      });
      return (
        '<ol class="whisper-callstack" role="listbox" aria-label="Call stack" tabindex="0">' +
        rows.join("") +
        "</ol>"
      );
    }
  }

  return { CallStackNavigator, DebugError };
});
