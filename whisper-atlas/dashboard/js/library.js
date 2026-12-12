/**
 * ATLAS-253 / ATLAS-270: Model Library & Unregister Source-Safety Notice.
 */

export class ModelLibraryController {
  constructor(options = {}) {
    this.fetchImpl = options.fetchImpl || (typeof fetch !== "undefined" ? fetch.bind(globalThis) : null);
    this.models = [];
  }

  async refresh() {
    if (!this.fetchImpl) throw new Error("fetch implementation required");
    const res = await this.fetchImpl("/api/models", { method: "GET" });
    if (!res.ok) throw new Error(`Failed to list models: ${res.status}`);
    const data = await res.json();
    this.models = Array.isArray(data.models) ? data.models : [];
    return this.models;
  }
}

export function buildUnregisterNotice(model) {
  const path = model?.canonical_path || model?.path || "(unknown path)";
  return `Unregister "${model?.alias || model?.model_id}" from Whisper ATLAS? Your original weight file on disk (${path}) will NOT be deleted.`;
}

export async function unregisterModelWithNotice(model, confirmFn, fetchImpl = globalThis.fetch) {
  const notice = buildUnregisterNotice(model);
  if (typeof confirmFn === "function" && !confirmFn(notice)) {
    return { cancelled: true, notice };
  }
  const res = await fetchImpl(`/api/models/${encodeURIComponent(model.model_id)}`, {
    method: "DELETE",
  });
  if (!res.ok) {
    throw new Error(`Unregister failed: ${res.status}`);
  }
  const data = await res.json();
  return { cancelled: false, notice, ...data };
}
