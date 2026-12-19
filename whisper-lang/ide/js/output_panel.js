(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperOutputPanel = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  class OutputPanel {
    constructor() {
      this.entries = [];
      this.lastExitCode = null;
    }

    clear() {
      this.entries = [];
      this.lastExitCode = null;
    }

    append(level, message, source = "whisper") {
      if (!["info", "warning", "error"].includes(level)) {
        throw new Error(`Invalid log level: ${level}`);
      }
      const entry = { level, message: String(message), source, timestamp: Date.now() };
      this.entries.push(entry);
      return entry;
    }

    recordResult(exitCode, stdout = "", stderr = "") {
      this.lastExitCode = exitCode;
      if (stdout) {
        for (const line of String(stdout).split(/\r?\n/)) {
          if (!line) continue;
          const level = /\bwarning\b/i.test(line) ? "warning" : "info";
          this.append(level, line, "stdout");
        }
      }
      if (stderr) {
        for (const line of String(stderr).split(/\r?\n/)) {
          if (!line) continue;
          const level = /\bwarning\b/i.test(line) ? "warning" : "error";
          this.append(level, line, "stderr");
        }
      }
      return {
        exitCode: this.lastExitCode,
        warnings: this.getByLevel("warning").length,
        errors: this.getByLevel("error").length,
      };
    }

    getByLevel(level) {
      return this.entries.filter((e) => e.level === level);
    }
  }

  return { OutputPanel };
});
