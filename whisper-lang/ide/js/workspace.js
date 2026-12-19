(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperWorkspaceManager = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  class WorkspaceManager {
    constructor(options = {}) {
      this.workspaces = new Map();
      this.activeWorkspaceId = null;
      this.onChange = typeof options.onChange === "function" ? options.onChange : null;
    }

    openWorkspace(id, rootPath, files = []) {
      if (!id || !rootPath) {
        throw new Error("Workspace id and rootPath are required");
      }
      const normalizedFiles = new Map();
      for (const f of files) {
        if (typeof f === "string") {
          normalizedFiles.set(f, { path: f, content: "", dirty: false });
        } else if (f && f.path) {
          normalizedFiles.set(f.path, {
            path: f.path,
            content: f.content || "",
            dirty: Boolean(f.dirty),
          });
        }
      }
      const ws = {
        id,
        rootPath,
        files: normalizedFiles,
        activeFile: normalizedFiles.size > 0 ? normalizedFiles.keys().next().value : null,
        openedAt: Date.now(),
      };
      this.workspaces.set(id, ws);
      this.activeWorkspaceId = id;
      this._emit("open", ws);
      return ws;
    }

    switchWorkspace(id) {
      if (!this.workspaces.has(id)) {
        throw new Error(`Unknown workspace: ${id}`);
      }
      this.activeWorkspaceId = id;
      const ws = this.workspaces.get(id);
      this._emit("switch", ws);
      return ws;
    }

    getActiveWorkspace() {
      if (!this.activeWorkspaceId) return null;
      return this.workspaces.get(this.activeWorkspaceId) || null;
    }

    selectFile(filePath) {
      const ws = this.getActiveWorkspace();
      if (!ws) throw new Error("No active workspace");
      if (!ws.files.has(filePath)) {
        ws.files.set(filePath, { path: filePath, content: "", dirty: false });
      }
      ws.activeFile = filePath;
      this._emit("selectFile", { workspaceId: ws.id, filePath });
      return ws.files.get(filePath);
    }

    updateFileContent(filePath, content) {
      const ws = this.getActiveWorkspace();
      if (!ws) throw new Error("No active workspace");
      const entry = ws.files.get(filePath) || { path: filePath, content: "", dirty: false };
      entry.content = content;
      entry.dirty = true;
      ws.files.set(filePath, entry);
      this._emit("dirty", { workspaceId: ws.id, filePath });
      return entry;
    }

    listWorkspaces() {
      return Array.from(this.workspaces.values()).map((ws) => ({
        id: ws.id,
        rootPath: ws.rootPath,
        activeFile: ws.activeFile,
        fileCount: ws.files.size,
      }));
    }

    _emit(event, payload) {
      if (this.onChange) this.onChange(event, payload);
    }
  }

  return { WorkspaceManager };
});
