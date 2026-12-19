(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperBreakpoints = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  class BreakpointGutter {
    constructor(debugBridge) {
      this.debugBridge = debugBridge || null;
      this.breakpoints = new Map();
    }

    async toggle(file, line) {
      if (!file || !Number.isInteger(line) || line < 1) {
        throw new Error("Valid file and 1-based line number required");
      }
      if (!this.breakpoints.has(file)) {
        this.breakpoints.set(file, new Set());
      }
      const lines = this.breakpoints.get(file);
      const added = !lines.has(line);
      if (added) {
        lines.add(line);
      } else {
        lines.delete(line);
      }
      if (this.debugBridge && typeof this.debugBridge.syncBreakpoints === "function") {
        await this.debugBridge.syncBreakpoints(file, this.getForFile(file));
      }
      return added;
    }

    getForFile(file) {
      const lines = this.breakpoints.get(file);
      return lines ? Array.from(lines).sort((a, b) => a - b) : [];
    }

    clearFile(file) {
      this.breakpoints.delete(file);
    }
  }

  return { BreakpointGutter };
});
