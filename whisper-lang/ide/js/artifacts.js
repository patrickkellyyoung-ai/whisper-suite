(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperArtifacts = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  class ArtifactExplorer {
    constructor() {
      this.artifacts = [];
    }

    setArtifacts(items) {
      if (!Array.isArray(items)) {
        throw new Error("Artifacts must be an array");
      }
      this.artifacts = items.map((item) => ({
        name: item.name,
        path: item.path,
        kind: item.kind || "binary",
        sizeBytes: Number(item.sizeBytes || 0),
        sha256: item.sha256 || "",
      }));
      return this.artifacts;
    }

    filterByKind(kind) {
      if (!kind) return this.artifacts;
      return this.artifacts.filter((a) => a.kind === kind);
    }

    totalSizeBytes() {
      return this.artifacts.reduce((acc, a) => acc + a.sizeBytes, 0);
    }

    findByName(name) {
      return this.artifacts.find((a) => a.name === name) || null;
    }
  }

  return { ArtifactExplorer };
});
