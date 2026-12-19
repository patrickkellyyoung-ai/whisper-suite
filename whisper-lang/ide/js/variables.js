(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperVariables = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  class VariableInspector {
    constructor(debugBridge) {
      this.debugBridge = debugBridge || null;
      this.frames = new Map();
    }

    async refreshLocals(frameId = 0) {
      if (!this.debugBridge || typeof this.debugBridge.getLocals !== "function") {
        throw new Error("debugBridge with getLocals() is required");
      }
      const locals = await this.debugBridge.getLocals(frameId);
      const normalized = Array.isArray(locals) ? locals : [];
      this.frames.set(frameId, normalized);
      return normalized;
    }

    getLocals(frameId = 0) {
      return this.frames.get(frameId) || [];
    }

    findVariable(name, frameId = 0) {
      return this.getLocals(frameId).find((v) => v.name === name) || null;
    }

    clear() {
      this.frames.clear();
    }
  }

  return { VariableInspector };
});
