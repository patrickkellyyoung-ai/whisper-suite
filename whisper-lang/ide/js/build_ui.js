(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperBuildUI = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const ACTIONS = ["run", "build", "check", "test"];

  class BuildToolbar {
    constructor(cliInvoker, onOutput) {
      this.cliInvoker = cliInvoker;
      this.onOutput = typeof onOutput === "function" ? onOutput : () => {};
      this.busy = false;
    }

    async execute(action, targetFile = "main.wh") {
      if (!ACTIONS.includes(action)) {
        throw new Error(`Unsupported toolbar action: ${action}`);
      }
      if (typeof this.cliInvoker !== "function") {
        throw new Error("cliInvoker function is required");
      }
      if (this.busy) {
        throw new Error("A CLI command is already running");
      }
      this.busy = true;
      try {
        const result = await this.cliInvoker([action, targetFile]);
        this.onOutput({ action, targetFile, result });
        return result;
      } finally {
        this.busy = false;
      }
    }
  }

  return { ACTIONS, BuildToolbar };
});
