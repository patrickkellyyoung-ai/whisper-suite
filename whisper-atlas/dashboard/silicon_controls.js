/** Live controls for server-bound Silicon model sessions; no optimistic success state. */
export class SiliconControls {
  constructor(root, { apiBase = window.location.origin } = {}) {
    if (!(root instanceof Element)) throw new TypeError("Silicon controls require a DOM element");
    this.root = root;
    this.apiBase = apiBase.replace(/\/$/, "");
    this.performance = null;
    this.layers = [];
    this.busy = false;
    root.innerHTML = `
      <h2>Pure-Silicon Model Controls</h2>
      <p class="muted">Controls apply only to server-bound model sessions and activation hooks.</p>
      <div class="row" style="margin:0.75rem 0">
        <span class="badge" data-engine-badge>Checking bound session...</span>
        <button class="btn-sec" type="button" data-refresh>Refresh controls</button>
      </div>
      <label><input type="checkbox" data-speculative disabled> Speculative decoding</label>
      <p class="muted" data-performance-error role="alert" hidden></p>
      <div data-steering style="margin-top:0.75rem"></div>
      <p class="muted" data-steering-error role="alert" hidden></p>`;
    this.badge = root.querySelector("[data-engine-badge]");
    this.badge.title = "Bound controls only; not model-inference or performance certification.";
    this.speculative = root.querySelector("[data-speculative]");
    this.refreshButton = root.querySelector("[data-refresh]");
    this.speculative.addEventListener("change", () => this.updatePerformance(this.speculative.checked));
    this.refreshButton.addEventListener("click", () => this.refresh());
  }

  async request(path, body) {
    const abort = new AbortController();
    const timeout = setTimeout(() => abort.abort(), 30000);
    try {
      const response = await fetch(this.apiBase + path, {
        method: body === undefined ? "GET" : "POST",
        headers: { "Content-Type": "application/json" },
        ...(body === undefined ? {} : { body: JSON.stringify(body) }),
        signal: abort.signal,
      });
      const state = await response.json();
      if (!response.ok) throw new Error(`${state.error?.message || "Request failed"} (HTTP ${response.status})`);
      return state;
    } finally {
      clearTimeout(timeout);
    }
  }

  error(area, error) {
    const node = this.root.querySelector(`[data-${area}-error]`);
    node.textContent = error ? `${area}: ${error.message || String(error)}` : "";
    node.hidden = !error;
  }

  setBusy(value) {
    this.busy = value;
    this.refreshButton.disabled = value;
    this.speculative.disabled = value || !this.performance || !this.performance.draft_bound;
    for (const input of this.root.querySelectorAll("[data-steering] input")) input.disabled = value;
  }

  acceptPerformance(state) {
    if (typeof state.speculative !== "boolean" || typeof state.draft_bound !== "boolean"
        || typeof state.device !== "string") throw new Error("Invalid performance response");
    this.performance = state;
    this.speculative.checked = state.speculative;
    this.badge.textContent = `Pure-Silicon controls: bound session (${state.device})`;
    this.badge.className = "badge ok";
    this.error("performance", null);
  }

  async refresh() {
    if (this.busy) return;
    this.setBusy(true);
    try {
      const [performance, steering] = await Promise.allSettled([
        this.request("/v1/atlas/performance"), this.request("/v1/atlas/steering"),
      ]);
      try {
        if (performance.status === "rejected") throw performance.reason;
        this.acceptPerformance(performance.value);
      } catch (error) {
        this.performance = null;
        this.speculative.checked = false;
        this.badge.textContent = "Pure-Silicon controls unavailable";
        this.badge.className = "badge warn";
        this.error("performance", error);
      }
      try {
        if (steering.status === "rejected") throw steering.reason;
        const layers = steering.value.layers;
        if (!Array.isArray(layers) || layers.some(layer => !Number.isInteger(layer.layer) || layer.layer < 0
            || !Number.isFinite(layer.strength) || typeof layer.enabled !== "boolean")) {
          throw new Error("Invalid steering response");
        }
        this.layers = layers;
        this.error("steering", null);
      } catch (error) {
        this.layers = [];
        this.error("steering", error);
      }
      this.renderSteering();
    } finally {
      this.setBusy(false);
    }
  }

  renderSteering() {
    const host = this.root.querySelector("[data-steering]");
    host.replaceChildren();
    if (!this.layers.length) {
      const message = document.createElement("p");
      message.className = "muted";
      message.textContent = "No registered steering directions.";
      host.append(message);
    }
    for (const state of this.layers) {
      const row = document.createElement("div");
      row.className = "row";
      const label = document.createElement("label");
      label.textContent = `Layer ${state.layer} strength `;
      const slider = document.createElement("input");
      slider.type = "range";
      slider.min = String(Math.min(-4, state.strength));
      slider.max = String(Math.max(4, state.strength));
      slider.step = "0.05";
      slider.value = String(state.strength);
      slider.setAttribute("aria-label", `Layer ${state.layer} strength`);
      const output = document.createElement("output");
      output.textContent = String(state.strength);
      slider.addEventListener("input", () => { output.textContent = slider.value; });
      slider.addEventListener("change", () => this.updateLayer(state.layer, { strength: Number(slider.value) }));
      label.append(slider, output);
      const enableLabel = document.createElement("label");
      const enable = document.createElement("input");
      enable.type = "checkbox";
      enable.checked = state.enabled;
      enableLabel.append(enable, document.createTextNode(` Enable layer ${state.layer}`));
      enable.addEventListener("change", () => this.updateLayer(state.layer, { enabled: enable.checked }));
      row.append(label, enableLabel);
      host.append(row);
    }
  }

  async updatePerformance(enabled) {
    if (this.busy || !this.performance) {
      this.speculative.checked = Boolean(this.performance?.speculative);
      return;
    }
    this.setBusy(true);
    try {
      this.acceptPerformance(await this.request("/v1/atlas/performance", { speculative: enabled }));
    } catch (error) {
      this.speculative.checked = this.performance.speculative;
      this.error("performance", error);
    } finally {
      this.setBusy(false);
    }
  }

  async updateLayer(layer, update) {
    if (this.busy) {
      this.renderSteering();
      this.setBusy(true);
      return;
    }
    this.setBusy(true);
    try {
      const state = await this.request("/v1/atlas/steering", { layer, ...update });
      if (state.layer !== layer || !Number.isFinite(state.strength) || typeof state.enabled !== "boolean") {
        throw new Error("Invalid steering update response");
      }
      this.layers = this.layers.map(previous => previous.layer === layer ? state : previous);
      this.error("steering", null);
    } catch (error) {
      this.error("steering", error);
    } finally {
      this.renderSteering();
      this.setBusy(false);
    }
  }
}

export async function mountSiliconControls(root, options) {
  const controller = new SiliconControls(root, options);
  await controller.refresh();
  return controller;
}
