/* Controls delegate execution to the standalone debugger through the bridge. */
const STATES = new Set(["idle", "running", "pausing", "paused", "stopping", "stopped", "finished", "failed", "offline"]);

export function httpDebugTransport(baseURL, fetcher = globalThis.fetch) {
  return async (action, data = {}, signal) => {
    const response = await fetcher(`${baseURL.replace(/\/$/, "")}/api/debug`, {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action, ...data}), signal,
    });
    const payload = await response.json();
    if (!response.ok || payload.error && typeof payload.error === "object") {
      throw new Error(payload.error?.message || `Debugger bridge returned HTTP ${response.status}`);
    }
    return payload;
  };
}

export class DebugControls {
  constructor(root, {transport, source, pollInterval = 100} = {}) {
    if (!root || typeof transport !== "function" || typeof source !== "function") throw new TypeError("root, debugger transport and source getter required");
    if (!Number.isFinite(pollInterval) || pollInterval < 10) throw new RangeError("pollInterval must be at least 10 ms");
    this.root = root;
    this.transport = transport;
    this.source = source;
    this.pollInterval = pollInterval;
    this.snapshot = {state: "idle", session: null, locals: {}, stack: [], error: null};
    this.buttons = new Map();
    this.epoch = 0;
    this.busy = false;
    this.disposed = false;
    for (const [action, label] of [["start", "Start"], ["pause", "Pause"], ["continue", "Continue"], ["step-over", "Step over"], ["stop", "Stop"]]) {
      const button = root.ownerDocument.createElement("button");
      button.type = "button";
      button.dataset.debugAction = action;
      button.textContent = label;
      button.addEventListener("click", () => {
        this.command(action).catch(error => {
          if (error.name !== "AbortError") this.status.textContent = error.message;
        });
      });
      root.append(button);
      this.buttons.set(action, button);
    }
    this.status = root.ownerDocument.createElement("output");
    this.status.setAttribute("aria-live", "polite");
    this.status.dataset.debugStatus = "";
    root.append(this.status);
    this.render();
  }

  allowed(action) {
    const state = this.snapshot.state;
    if (action === "start") return ["idle", "finished", "stopped", "failed", "offline"].includes(state);
    if (action === "pause") return state === "running";
    if (action === "continue" || action === "step-over") return state === "paused";
    if (action === "stop") return ["running", "pausing", "paused"].includes(state)
      || (state === "offline" && typeof this.snapshot.session === "string");
    return false;
  }

  render() {
    for (const [action, button] of this.buttons) button.disabled = !this.allowed(action) || (this.busy && action !== "stop");
    this.status.textContent = this.snapshot.error ? `${this.snapshot.state}: ${this.snapshot.error}` : this.snapshot.state;
    this.root.dispatchEvent(new this.root.ownerDocument.defaultView.CustomEvent("whisper:debug-state",
      {bubbles: true, detail: this.snapshot}));
  }

  applySnapshot(snapshot) {
    if (!snapshot || !STATES.has(snapshot.state)) throw new TypeError("invalid debugger snapshot");
    if (!["idle", "offline"].includes(snapshot.state) && (typeof snapshot.session !== "string" || !snapshot.session)) throw new TypeError("debugger session ID required");
    this.snapshot = snapshot;
    this.render();
  }

  schedule() {
    clearTimeout(this.timer);
    if (!this.disposed && ["running", "pausing", "stopping"].includes(this.snapshot.state)) {
      this.timer = setTimeout(() => this.poll(), this.pollInterval);
    }
  }

  async poll() {
    const epoch = this.epoch;
    if (this.busy || this.disposed) { this.schedule(); return; }
    try {
      const snapshot = await this.transport("status", {session: this.snapshot.session});
      if (epoch === this.epoch && !this.disposed) this.applySnapshot(snapshot);
    } catch (error) {
      if (epoch === this.epoch && !this.disposed) {
        this.applySnapshot({...this.snapshot, state: "offline", error: error.message});
      }
    }
    this.schedule();
  }

  async command(action, options = {}) {
    if (this.disposed || !this.allowed(action) || (this.busy && action !== "stop")) throw new Error(`Cannot ${action} while debugger is ${this.snapshot.state}`);
    const epoch = ++this.epoch;
    clearTimeout(this.timer);
    this.abort?.abort();
    const abort = new AbortController();
    this.abort = abort;
    this.busy = true;
    this.render();
    const data = action === "start" ? {breakpoints: [0], ...options, source: this.source()} : {session: this.snapshot.session};
    try {
      const snapshot = await this.transport(action, data, abort.signal);
      if (epoch === this.epoch && !this.disposed) this.applySnapshot(snapshot);
      return snapshot;
    } catch (error) {
      if (epoch === this.epoch && !this.disposed) {
        this.applySnapshot({...this.snapshot, state: "offline", error: error.message});
      }
      throw error;
    } finally {
      if (epoch === this.epoch) {
        this.busy = false;
        this.render();
        this.schedule();
      }
    }
  }

  dispose() {
    this.disposed = true;
    this.epoch += 1;
    clearTimeout(this.timer);
    this.abort?.abort();
    for (const button of this.buttons.values()) button.remove();
    this.status.remove();
  }
}
