/**
 * ATLAS-257: Execution Profile editor (Device, GPU layers, Context, Quant).
 * Creates/edits multiple profiles per model, previews dual-RTX-3050 layer placement,
 * and saves profiles cleanly to the SQLite registry.
 */

export function previewDual3050Placement(totalLayers, gpuLayers, vramPerLayerMb = 128) {
  const total = Math.max(1, Number(totalLayers || 1));
  const gpu = Math.min(total, Math.max(0, Number(gpuLayers || 0)));
  const gpu0 = Math.ceil(gpu / 2);
  const gpu1 = gpu - gpu0;
  const cpu = total - gpu;
  return {
    gpu0Layers: gpu0,
    gpu1Layers: gpu1,
    cpuLayers: cpu,
    gpu0VramMb: gpu0 * vramPerLayerMb,
    gpu1VramMb: gpu1 * vramPerLayerMb,
  };
}

export class ProfileEditorController {
  constructor(options = {}) {
    this.fetchImpl = options.fetchImpl || (typeof fetch !== "undefined" ? fetch.bind(globalThis) : null);
  }

  async saveProfile(modelId, profile) {
    if (!this.fetchImpl) {
      throw new Error("fetch implementation required");
    }
    const payload = {
      name: String(profile.name || "default"),
      device: String(profile.device || "dual-3050"),
      gpu_layers: Number(profile.gpu_layers ?? 0),
      context_length: Number(profile.context_length ?? 4096),
      quant: String(profile.quant || "Q4_0"),
    };
    const res = await this.fetchImpl(`/api/models/${encodeURIComponent(modelId)}/profiles`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      throw new Error(`Save profile failed: ${res.status}`);
    }
    return await res.json();
  }
}
