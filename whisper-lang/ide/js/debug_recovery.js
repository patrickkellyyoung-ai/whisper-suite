(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperDebugRecovery = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  class DebugRecoveryManager {
    constructor(options = {}) {
      this.maxRestarts = Number.isInteger(options.maxRestarts) ? options.maxRestarts : 3;
      this.restartCount = 0;
      this.state = "idle";
      this.onRecover = typeof options.onRecover === "function" ? options.onRecover : null;
    }

    async handleTermination(exitCode, signal = null, restartFn = null) {
      if (exitCode === 0 && !signal) {
        this.state = "stopped";
        return { recovered: false, reason: "clean_exit" };
      }
      if (this.restartCount >= this.maxRestarts) {
        this.state = "failed";
        return { recovered: false, reason: "max_restarts_exceeded" };
      }
      this.restartCount += 1;
      this.state = "recovering";
      if (typeof restartFn === "function") {
        await restartFn(this.restartCount);
      }
      this.state = "running";
      if (this.onRecover) {
        this.onRecover({ attempt: this.restartCount, exitCode, signal });
      }
      return { recovered: true, attempt: this.restartCount };
    }

    reset() {
      this.restartCount = 0;
      this.state = "idle";
    }
  }

  return { DebugRecoveryManager };
});
