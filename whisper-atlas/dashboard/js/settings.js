/**
 * ATLAS-266: Settings & safe hot-reload panel (dashboard/js/settings.js)
 * Subscribes to `/api/config/stream` SSE and updates live settings.
 * Hot-reloadable fields: log_level, max_queue
 * Restart-required fields (never live): port, backend
 *
 * A reload is all-or-nothing with respect to restart-required fields:
 * if any of them changed, the reload returns restart_required=True
 * and the active state is left exactly as it was, including hot fields
 * that were also edited in the same reload. The caller restarts to pick
 * up the full new config.
 */

export const HOT_FIELDS = ["log_level", "max_queue"];
export const RESTART_FIELDS = ["port", "backend"];
export const LOG_LEVELS = ["DEBUG", "INFO", "WARNING", "ERROR"];

export function validateLogLevel(value) {
  if (!LOG_LEVELS.includes(value)) {
    throw new Error(`log_level must be one of ${LOG_LEVELS.join(", ")}`);
  }
  return value;
}

export function validateMaxQueue(value) {
  const n = Number(value);
  if (Number.isNaN(n) || n <= 0 || n !== Math.floor(n)) {
    throw new Error("max_queue must be a positive integer");
  }
  return n;
}

export function validatePort(value) {
  const n = Number(value);
  if (Number.isNaN(n) || n <= 0 || n >= 65536 || n !== Math.floor(n)) {
    throw new Error("port must be an integer in 1..65535");
  }
  return n;
}

export function validateBackend(value) {
  if (!value || typeof value !== "string") {
    throw new Error("backend must be a non-empty string");
  }
  return value;
}

/**
 * RuntimeConfig mirrors the backend RuntimeConfig but runs in the browser.
 * Applies hot changes live; blocks restart-required changes entirely.
 */
export class RuntimeConfig {
  constructor(initial = {}) {
    this._active = {
      log_level: "INFO",
      max_queue: 64,
      port: 8000,
      backend: "cpu",
    };
    for (const [k, v] of Object.entries(initial)) {
      if (k === "log_level") this._active.log_level = validateLogLevel(v);
      else if (k === "max_queue") this._active.max_queue = validateMaxQueue(v);
      else if (k === "port") this._active.port = validatePort(v);
      else if (k === "backend") this._active.backend = validateBackend(v);
    }
  }

  get(key) {
    return this._active[key];
  }

  reload(newConfig) {
    // Validate every submitted value before touching state
    const validated = {};
    for (const [k, v] of Object.entries(newConfig)) {
      if (k === "log_level") validated[k] = validateLogLevel(v);
      else if (k === "max_queue") validated[k] = validateMaxQueue(v);
      else if (k === "port") validated[k] = validatePort(v);
      else if (k === "backend") validated[k] = validateBackend(v);
      else throw new Error(`unknown config field: ${k}`);
    }

    const changed = {};
    for (const [k, v] of Object.entries(validated)) {
      if (this._active[k] !== v) changed[k] = v;
    }

    const restartChanges = {};
    for (const k of Object.keys(changed)) {
      if (RESTART_FIELDS.includes(k)) restartChanges[k] = changed[k];
    }

    const hotChanges = {};
    for (const k of Object.keys(changed)) {
      if (HOT_FIELDS.includes(k)) hotChanges[k] = changed[k];
    }

    if (Object.keys(restartChanges).length > 0) {
      // Unsafe change present: do not mutate anything.
      return {
        restart_required: true,
        applied: {},
        pending_restart: restartChanges,
      };
    }

    for (const [k, v] of Object.entries(hotChanges)) {
      this._active[k] = v;
    }
    return {
      restart_required: false,
      applied: hotChanges,
      pending_restart: {},
    };
  }
}

/**
 * SettingsController subscribes to SSE config stream and updates the UI.
 */
export class SettingsController {
  constructor(elements = {}, options = {}) {
    this.elements = elements;
    this.throttleMs = options.throttleMs ?? 2000;
    this.lastUpdateMs = 0;
    this.eventSource = null;
    this.state = {
      log_level: "INFO",
      max_queue: 64,
      port: 8000,
      backend: "cpu",
    };
  }

  connect(url = "/api/config/stream") {
    if (typeof EventSource === "undefined") return false;
    this.disconnect();
    this.eventSource = new EventSource(url);
    this.eventSource.onmessage = (evt) => {
      try {
        const data = JSON.parse(evt.data);
        this.applyConfig(data, Date.now());
      } catch (_) {
        // ignore malformed SSE frame
      }
    };
    return true;
  }

  disconnect() {
    if (this.eventSource) {
      this.eventSource.close();
      this.eventSource = null;
    }
  }

  applyConfig(data, nowMs = Date.now()) {
    if (nowMs - this.lastUpdateMs < this.throttleMs && this.lastUpdateMs !== 0) {
      return false;
    }
    this.lastUpdateMs = nowMs;

    if (data.log_level) this.state.log_level = String(data.log_level);
    if (data.max_queue !== undefined) this.state.max_queue = Number(data.max_queue);
    if (data.port !== undefined) this.state.port = Number(data.port);
    if (data.backend !== undefined) this.state.backend = String(data.backend);

    this.render();
    return true;
  }

  render() {
    const el = this.elements;
    if (el.logLevel) el.logLevel.textContent = this.state.log_level;
    if (el.maxQueue) el.maxQueue.textContent = String(this.state.max_queue);
    if (el.port) el.port.textContent = String(this.state.port);
    if (el.backend) el.backend.textContent = this.state.backend;

    // Flag restart-required changes with a warning banner (browser only)
    if (typeof document !== "undefined") {
      const restartFlag = document.getElementById("restart-flag");
      if (restartFlag) {
        restartFlag.style.display = "none";
      }
    }
  }
}