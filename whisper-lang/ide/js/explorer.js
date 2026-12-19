(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperExplorer = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  function normalizePath(value) {
    if (typeof value !== "string" || !value.trim()) throw new Error("A relative project path is required");
    const raw = value.replace(/\\/g, "/");
    if (raw.startsWith("/") || /^[A-Za-z]:/.test(raw)) throw new Error("Project paths must be relative");
    const parts = raw.split("/").filter((part) => part && part !== ".");
    if (!parts.length || parts.some((part) => part === ".." || /[\0-\x1f]/.test(part))) {
      throw new Error("Project path contains an invalid segment");
    }
    return parts.join("/");
  }

  class ProjectFileTree {
    constructor(entries = []) {
      this.files = new Map();
      this.directories = new Set([""]);
      this.selectedPath = null;
      this.onChange = null;
      this.onSelect = null;
      const list = entries instanceof Map ? Array.from(entries, ([path, content]) => ({ path, content })) : entries;
      for (const entry of list) {
        if (typeof entry === "string") this.createFile(entry, "", { silent: true });
        else if (entry && entry.path) this.createFile(entry.path, entry.content || "", { silent: true });
      }
    }

    _ensureParents(path) {
      const parts = path.split("/");
      parts.pop();
      let current = "";
      for (const part of parts) {
        current = current ? `${current}/${part}` : part;
        if (this.files.has(current)) throw new Error(`A file already occupies directory path: ${current}`);
        this.directories.add(current);
      }
    }

    _exists(path) { return this.files.has(path) || this.directories.has(path); }

    _changed(type, path) {
      if (this.onChange) this.onChange({ type, path, files: this.snapshot() });
    }

    createFile(path, content = "", options = {}) {
      path = normalizePath(path);
      if (this._exists(path)) throw new Error(`Project path already exists: ${path}`);
      if (typeof content !== "string") throw new TypeError("File content must be a string");
      this._ensureParents(path);
      this.files.set(path, content);
      this.selectedPath = path;
      if (!options.silent) this._changed("create-file", path);
      return path;
    }

    createDirectory(path, options = {}) {
      path = normalizePath(path);
      if (this._exists(path)) throw new Error(`Project path already exists: ${path}`);
      this._ensureParents(`${path}/.entry`);
      this.directories.add(path);
      if (!options.silent) this._changed("create-directory", path);
      return path;
    }

    rename(path, newName) {
      path = normalizePath(path);
      if (typeof newName !== "string" || !newName.trim() || /[/\\\0-\x1f]/.test(newName) || newName === "." || newName === "..") {
        throw new Error("New name must be one valid path segment");
      }
      if (!this._exists(path)) throw new Error(`Project path does not exist: ${path}`);
      const parent = path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "";
      const next = normalizePath(parent ? `${parent}/${newName}` : newName);
      if (next === path) return path;
      if (next.startsWith(`${path}/`)) throw new Error("A directory cannot be moved inside itself");
      const movingFiles = Array.from(this.files.entries()).filter(([item]) => item === path || item.startsWith(`${path}/`));
      const movingDirs = Array.from(this.directories).filter((item) => item === path || item.startsWith(`${path}/`));
      if (this._exists(next) && !movingFiles.some(([item]) => item === next) && !movingDirs.includes(next)) {
        throw new Error(`Project path already exists: ${next}`);
      }
      const remap = (item) => item === path ? next : `${next}${item.slice(path.length)}`;
      for (const [oldPath] of movingFiles) this.files.delete(oldPath);
      for (const oldPath of movingDirs) this.directories.delete(oldPath);
      for (const [oldPath, content] of movingFiles) this.files.set(remap(oldPath), content);
      for (const oldPath of movingDirs) this.directories.add(remap(oldPath));
      if (!this.directories.has("")) this.directories.add("");
      if (this.selectedPath && (this.selectedPath === path || this.selectedPath.startsWith(`${path}/`))) {
        this.selectedPath = remap(this.selectedPath);
      }
      this._changed("rename", next);
      return next;
    }

    delete(path, options = {}) {
      path = normalizePath(path);
      if (!this._exists(path)) return false;
      const childFiles = Array.from(this.files.keys()).filter((item) => item.startsWith(`${path}/`));
      const childDirs = Array.from(this.directories).filter((item) => item.startsWith(`${path}/`));
      if ((childFiles.length || childDirs.length) && options.recursive !== true) {
        throw new Error(`Directory is not empty: ${path}`);
      }
      this.files.delete(path);
      this.directories.delete(path);
      for (const item of childFiles) this.files.delete(item);
      for (const item of childDirs) this.directories.delete(item);
      if (this.selectedPath && (this.selectedPath === path || this.selectedPath.startsWith(`${path}/`))) {
        this.selectedPath = null;
      }
      this._changed("delete", path);
      return true;
    }

    readFile(path) { return this.files.get(normalizePath(path)); }

    writeFile(path, content) {
      path = normalizePath(path);
      if (!this.files.has(path)) throw new Error(`Project file does not exist: ${path}`);
      if (typeof content !== "string") throw new TypeError("File content must be a string");
      this.files.set(path, content);
      this._changed("write-file", path);
    }

    snapshot() {
      return Array.from(this.files, ([path, content]) => ({ path, content }))
        .sort((a, b) => a.path.localeCompare(b.path));
    }

    tree() {
      const rootNode = { name: "", path: "", type: "directory", children: [] };
      const index = new Map([["", rootNode]]);
      const ensureDirectory = (path) => {
        if (index.has(path)) return index.get(path);
        const parentPath = path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "";
        const node = { name: path.slice(parentPath ? parentPath.length + 1 : 0), path, type: "directory", children: [] };
        index.set(path, node);
        ensureDirectory(parentPath).children.push(node);
        return node;
      };
      for (const path of this.directories) if (path) ensureDirectory(path);
      for (const [path] of this.files) {
        const parentPath = path.includes("/") ? path.slice(0, path.lastIndexOf("/")) : "";
        const node = { name: path.slice(parentPath ? parentPath.length + 1 : 0), path, type: "file" };
        ensureDirectory(parentPath).children.push(node);
      }
      const sort = (node) => {
        node.children.sort((a, b) => (a.type === b.type ? a.name.localeCompare(b.name) : a.type === "directory" ? -1 : 1));
        for (const child of node.children) if (child.type === "directory") sort(child);
      };
      sort(rootNode);
      return rootNode;
    }

    mount(container, options = {}) {
      if (!container || !container.ownerDocument) throw new TypeError("A DOM container is required");
      this.onSelect = typeof options.onSelect === "function" ? options.onSelect : null;
      const render = () => {
        const doc = container.ownerDocument;
        const list = doc.createElement("ul");
        list.className = "whisper-project-tree";
        list.setAttribute("role", "tree");
        const addNodes = (parent, nodes) => {
          for (const node of nodes) {
            const row = doc.createElement("li");
            row.setAttribute("role", "treeitem");
            row.dataset.path = node.path;
            row.dataset.kind = node.type;
            if (node.type === "directory") {
              row.setAttribute("aria-expanded", "true");
              const label = doc.createElement("button");
              label.type = "button";
              label.dataset.path = node.path;
              label.setAttribute("aria-current", node.path === this.selectedPath ? "page" : "false");
              label.textContent = `▾ ${node.name}`;
              label.addEventListener("click", () => { this.selectedPath = node.path; render(); });
              row.appendChild(label);
              const nested = doc.createElement("ul");
              nested.setAttribute("role", "group");
              addNodes(nested, node.children);
              row.appendChild(nested);
            } else {
              const button = doc.createElement("button");
              button.type = "button";
              button.textContent = node.name;
              button.dataset.path = node.path;
              button.setAttribute("role", "treeitem");
              button.setAttribute("aria-current", node.path === this.selectedPath ? "page" : "false");
              button.addEventListener("click", () => {
                this.selectedPath = node.path;
                render();
                if (this.onSelect) this.onSelect(node.path, this.readFile(node.path));
              });
              row.appendChild(button);
            }
            parent.appendChild(row);
          }
        };
        addNodes(list, this.tree().children);
        container.replaceChildren(list);
      };
      const prior = this.onChange;
      this.onChange = (change) => { if (prior) prior(change); render(); };
      render();
      return { render, destroy: () => { this.onChange = prior; container.replaceChildren(); } };
    }
  }

  function main() {
    const tree = new ProjectFileTree();
    tree.createFile("src/main.wh", "fn main() {}");
    tree.rename("src", "app");
    if (tree.readFile("app/main.wh") !== "fn main() {}") throw new Error("project tree smoke failed");
    tree.delete("app", { recursive: true });
    if (tree.files.size !== 0) throw new Error("project tree delete smoke failed");
    console.log("WHISP-126 PASS");
    return 0;
  }

  return { ProjectFileTree, normalizePath, main };
});

if (typeof module === "object" && module.exports && require.main === module) {
  process.exitCode = module.exports.main();
}
