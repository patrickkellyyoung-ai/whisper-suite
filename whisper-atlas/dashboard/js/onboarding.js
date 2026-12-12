/**
 * ATLAS-263: First-Run Onboarding wizard.
 * Guides first-time users to pick an existing model folder, detect GPUs,
 * register models with zero weight duplication, and run first inference.
 */

export class OnboardingWizard {
  constructor(options = {}) {
    this.fetchImpl = options.fetchImpl || (typeof fetch !== "undefined" ? fetch.bind(globalThis) : null);
    this.step = 1;
    this.gpus = [];
    this.registeredModel = null;
    this.firstOutput = null;
  }

  async detectGpus() {
    if (!this.fetchImpl) throw new Error("fetch implementation required");
    const res = await this.fetchImpl("/api/hardware/gpus", { method: "GET" });
    if (!res.ok) throw new Error(`GPU detection failed: ${res.status}`);
    const data = await res.json();
    this.gpus = Array.isArray(data.gpus) ? data.gpus : [];
    this.step = 2;
    return this.gpus;
  }

  async selectAndRegisterFolder(rootDir) {
    if (!this.fetchImpl) throw new Error("fetch implementation required");
    const discRes = await this.fetchImpl("/api/models/discover", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ root_dir: rootDir }),
    });
    if (!discRes.ok) throw new Error(`Discover failed: ${discRes.status}`);
    const disc = await discRes.json();
    const first = (disc.discovered || [])[0];
    if (!first) throw new Error("No models found in folder");

    const regRes = await this.fetchImpl("/api/models/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path: first.path }),
    });
    if (!regRes.ok) throw new Error(`Register failed: ${regRes.status}`);
    const reg = await regRes.json();
    this.registeredModel = reg.registered;
    this.step = 3;
    return this.registeredModel;
  }

  async runFirstInference(prompt = "Hello Whisper ATLAS!") {
    if (!this.fetchImpl) throw new Error("fetch implementation required");
    if (!this.registeredModel) throw new Error("No model registered yet");
    const res = await this.fetchImpl("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: this.registeredModel.model_id,
        messages: [{ role: "user", content: prompt }],
      }),
    });
    if (!res.ok) throw new Error(`Inference failed: ${res.status}`);
    this.firstOutput = await res.json();
    this.step = 4;
    return this.firstOutput;
  }
}
