(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperDebuggerV2 = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  class VisualDebuggerV2 {
    constructor() {
      this.breakpoints = new Map();
      this.callStack = [];
      this.watches = new Set();
      this.paused = false;
    }

    toggleBreakpoint(file, line) {
      if (!this.breakpoints.has(file)) this.breakpoints.set(file, new Set());
      const set = this.breakpoints.get(file);
      if (set.has(line)) {
        set.delete(line);
        return false;
      }
      set.add(line);
      return true;
    }

    addWatch(expr) {
      this.watches.add(expr);
    }

    pauseAt(frames) {
      this.paused = true;
      this.callStack = Array.isArray(frames) ? frames : [];
    }

    resume() {
      this.paused = false;
      this.callStack = [];
    }
  }

  return { VisualDebuggerV2 };
});
