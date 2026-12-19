(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperWizard = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  const VALID_TEMPLATES = new Set(["console", "library"]);

  class ProjectWizard {
    constructor(cliInvoker) {
      this.cliInvoker = cliInvoker;
    }

    buildArgs({ name, template = "console", targetDir = "." }) {
      if (!name || !/^[a-zA-Z0-9_-]+$/.test(name)) {
        throw new Error("Invalid project name");
      }
      if (!VALID_TEMPLATES.has(template)) {
        throw new Error(`Unsupported template: ${template}`);
      }
      const args = ["new", name, "--template", template];
      if (targetDir && targetDir !== ".") {
        args.push("--dir", targetDir);
      }
      return args;
    }

    async createProject(options) {
      if (typeof this.cliInvoker !== "function") {
        throw new Error("cliInvoker function is required");
      }
      const args = this.buildArgs(options);
      return this.cliInvoker(args);
    }
  }

  return { ProjectWizard, VALID_TEMPLATES };
});
