/**
 * ATLAS-254: Directory Discovery & One-Click Zero-Copy Register modal.
 * Scans a folder path via `/api/models/discover`, inspects metadata without
 * loading weights, and registers selected models via `/api/models/register`.
 */

export class DiscoverModalController {
  constructor(options = {}) {
    this.fetchImpl = options.fetchImpl || (typeof fetch !== "undefined" ? fetch.bind(globalThis) : null);
    this.discovered = [];
    this.selectedPaths = new Set();
    this.registered = [];
  }

  async scanDirectory(rootDir) {
    if (!this.fetchImpl) {
      throw new Error("fetch implementation required");
    }
    const res = await this.fetchImpl("/api/models/discover", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ root_dir: rootDir }),
    });
    if (!res.ok) {
      throw new Error(`Discover failed: ${res.status}`);
    }
    const data = await res.json();
    this.discovered = Array.isArray(data.discovered) ? data.discovered : [];
    this.selectedPaths.clear();
    return this.discovered;
  }

  toggleSelect(path) {
    if (this.selectedPaths.has(path)) {
      this.selectedPaths.delete(path);
      return false;
    }
    this.selectedPaths.add(path);
    return true;
  }

  async registerSelected() {
    if (!this.fetchImpl) {
      throw new Error("fetch implementation required");
    }
    const results = [];
    for (const path of this.selectedPaths) {
      const res = await this.fetchImpl("/api/models/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path }),
      });
      if (!res.ok) {
        throw new Error(`Register failed for ${path}: ${res.status}`);
      }
      const data = await res.json();
      results.push(data.registered);
    }
    this.registered = results;
    return results;
  }
}
