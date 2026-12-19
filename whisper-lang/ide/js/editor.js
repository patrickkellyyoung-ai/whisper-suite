(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperEditor = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  class MultiTabEditor {
    constructor(options = {}) {
      this.tabs = new Map();
      this.activeTab = null;
      this.onSave = typeof options.onSave === "function" ? options.onSave : null;
    }

    openTab(path, content = "") {
      if (!path) throw new Error("Tab path is required");
      if (!this.tabs.has(path)) {
        this.tabs.set(path, {
          path,
          content,
          savedContent: content,
          undoStack: [],
          redoStack: [],
          dirty: false,
        });
      }
      this.activeTab = path;
      return this.tabs.get(path);
    }

    closeTab(path) {
      const removed = this.tabs.delete(path);
      if (this.activeTab === path) {
        this.activeTab = this.tabs.size > 0 ? this.tabs.keys().next().value : null;
      }
      return removed;
    }

    edit(path, newContent) {
      const tab = this.tabs.get(path);
      if (!tab) throw new Error(`Tab not open: ${path}`);
      if (tab.content === newContent) return tab;
      tab.undoStack.push(tab.content);
      tab.redoStack = [];
      tab.content = newContent;
      tab.dirty = tab.content !== tab.savedContent;
      return tab;
    }

    undo(path = this.activeTab) {
      const tab = this.tabs.get(path);
      if (!tab || tab.undoStack.length === 0) return false;
      tab.redoStack.push(tab.content);
      tab.content = tab.undoStack.pop();
      tab.dirty = tab.content !== tab.savedContent;
      return true;
    }

    redo(path = this.activeTab) {
      const tab = this.tabs.get(path);
      if (!tab || tab.redoStack.length === 0) return false;
      tab.undoStack.push(tab.content);
      tab.content = tab.redoStack.pop();
      tab.dirty = tab.content !== tab.savedContent;
      return true;
    }

    async save(path = this.activeTab) {
      const tab = this.tabs.get(path);
      if (!tab) throw new Error(`Tab not open: ${path}`);
      if (this.onSave) {
        await this.onSave(tab.path, tab.content);
      }
      tab.savedContent = tab.content;
      tab.dirty = false;
      return tab;
    }
  }

  return { MultiTabEditor };
});
