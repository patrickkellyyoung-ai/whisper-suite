/** Live, bounded runtime log snapshots. Configure the server's --log-path. */
export class LogTailViewer {
  constructor({root = null, endpoint = "/api/logs",
               fetchImpl = globalThis.fetch ? globalThis.fetch.bind(globalThis) : null,
               intervalMs = 2000, limit = 200, onError = null} = {}) {
    if (typeof fetchImpl !== "function") throw new Error("fetch implementation required");
    if (!Number.isInteger(limit) || limit < 1 || limit > 500 ||
        !Number.isFinite(intervalMs) || intervalMs < 100) {
      throw new Error("limit must be 1-500 and polling interval at least 100ms");
    }
    this.root = root;
    this.endpoint = endpoint;
    this.fetchImpl = fetchImpl;
    this.intervalMs = intervalMs;
    this.limit = limit;
    this.onError = onError;
    this.subsystem = "";
    this.events = [];
    this.running = false;
    this.pending = null;
    this.timer = null;
    this.abort = null;
    this.generation = 0;
    if (root) this.mount();
  }

  mount() {
    const doc = this.root.ownerDocument;
    this.root.replaceChildren();
    const label = doc.createElement("label");
    label.textContent = "Filter subsystem ";
    this.filter = doc.createElement("input");
    this.filter.type = "text";
    this.filter.placeholder = "All subsystems";
    this.filter.addEventListener("input", () => {
      this.subsystem = this.filter.value.trim();
      this.render();
    });
    label.append(this.filter);
    this.status = doc.createElement("p");
    this.status.setAttribute("role", "status");
    this.status.textContent = "Waiting for runtime logs";
    this.output = doc.createElement("pre");
    this.output.setAttribute("aria-label", "Recent runtime logs");
    this.root.append(label, this.status, this.output);
  }

  render() {
    const filtered = this.events.filter(event =>
      !this.subsystem || (event.subsystem || event.hop) === this.subsystem);
    if (this.output) this.output.textContent = filtered.map(event => JSON.stringify(event)).join("\n");
    return filtered;
  }

  async refresh() {
    if (this.pending) return this.pending;
    const generation = this.generation;
    this.abort = new AbortController();
    this.pending = Promise.resolve().then(async () => {
      try {
        const separator = this.endpoint.includes("?") ? "&" : "?";
        const response = await this.fetchImpl(`${this.endpoint}${separator}limit=${this.limit}`, {
          cache: "no-store", signal: this.abort.signal,
        });
        if (!response.ok) throw new Error(`Runtime logs unavailable (HTTP ${response.status})`);
        const payload = await response.json();
        if (!Array.isArray(payload.events) || payload.events.some(event =>
          !event || typeof event !== "object" || Array.isArray(event))) {
          throw new Error("Invalid runtime log response");
        }
        if (generation !== this.generation) return this.events;
        this.events = payload.events.slice(-this.limit);
        this.render();
        if (this.status) this.status.textContent =
          `Live: ${this.events.length} recent events${payload.truncated ? " (tail truncated)" : ""}`;
        return this.events;
      } catch (error) {
        if (generation !== this.generation) return this.events;
        if (this.status) this.status.textContent = `Offline: ${error.message}; previous events retained`;
        throw error;
      } finally {
        this.pending = null;
        this.abort = null;
      }
    });
    return this.pending;
  }

  start() {
    if (this.running) return;
    if (!this.root && !this.onError) throw new Error("headless polling requires an onError callback");
    this.running = true;
    const tick = async () => {
      try {
        await this.refresh();
      } catch (error) {
        if (this.onError) this.onError(error);
      } finally {
        if (this.running) this.timer = setTimeout(tick, this.intervalMs);
      }
    };
    void tick();
  }

  stop() {
    this.running = false;
    this.generation += 1;
    clearTimeout(this.timer);
    if (this.abort) this.abort.abort();
  }
}

export function mountLogViewer(root, options = {}) {
  const viewer = new LogTailViewer({root, ...options});
  viewer.start();
  return viewer;
}

if (typeof process !== "undefined" && process.argv[1]) {
  const {pathToFileURL} = await import("node:url");
  if (import.meta.url === pathToFileURL(process.argv[1]).href) {
    const {main} = await import("../../tests/test_dashboard_logs.mjs");
    await main(LogTailViewer);
  }
}
