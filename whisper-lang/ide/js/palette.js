(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperPalette = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  class CommandPalette {
    constructor() {
      this.commands = [];
      this.shortcuts = new Map();
    }

    register(id, label, shortcut, handler) {
      const entry = { id, label, shortcut: shortcut || "", handler };
      this.commands.push(entry);
      if (shortcut) {
        this.shortcuts.set(shortcut.toLowerCase(), entry);
      }
      return entry;
    }

    search(query = "") {
      const q = String(query).toLowerCase().trim();
      if (!q) return this.commands;
      return this.commands.filter(
        (c) => c.label.toLowerCase().includes(q) || c.id.toLowerCase().includes(q)
      );
    }

    triggerShortcut(shortcut) {
      const entry = this.shortcuts.get(String(shortcut).toLowerCase());
      if (!entry || typeof entry.handler !== "function") return false;
      entry.handler();
      return true;
    }
  }

  return { CommandPalette };
});
