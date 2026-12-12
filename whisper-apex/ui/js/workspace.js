/**
 * APEX-129: Workspace files, changes & artifacts UI controller.
 */

export class WorkspacePanelController {
  constructor() {
    this.files = [];
    this.changes = [];
    this.artifacts = [];
  }

  setFiles(paths) {
    this.files = Array.isArray(paths) ? [...paths].sort() : [];
    return this.files;
  }

  addChange(path, status = "modified") {
    const existing = this.changes.find((c) => c.path === path);
    if (existing) {
      existing.status = status;
    } else {
      this.changes.push({ path, status });
    }
    return this.changes;
  }

  addArtifact(name, path, kind = "report") {
    this.artifacts.push({ name, path, kind });
    return this.artifacts;
  }

  filterFiles(query) {
    const q = String(query || "").toLowerCase();
    if (!q) return this.files;
    return this.files.filter((f) => f.toLowerCase().includes(q));
  }

  renderSummary() {
    return {
      fileCount: this.files.length,
      changeCount: this.changes.length,
      artifactCount: this.artifacts.length,
    };
  }
}
