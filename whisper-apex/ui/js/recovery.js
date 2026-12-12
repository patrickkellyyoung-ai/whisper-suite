/**
 * APEX-130: UI session & state recovery.
 *
 * The desktop shell can be closed, reloaded, or crash at any moment. This
 * module owns the durable side of that: it captures a *validated* UI session
 * (active view, open files, per-file scroll offsets, unsent draft, chosen
 * model), writes it as a versioned + checksummed envelope, and restores it on
 * the next boot with explicit reasons when it will not.
 *
 * Design:
 *  - `normaliseState(raw)` is the only way state enters the store, so a
 *    corrupt or hostile payload can never put the UI into an impossible state
 *    (unknown view, negative scroll, duplicate tabs, active file not open).
 *  - Envelopes carry a stable FNV-1a checksum over their own contents; a
 *    truncated or edited localStorage entry is rejected instead of restored.
 *  - Older schema versions are migrated forward (`migrateEnvelope`); unknown
 *    future versions are refused rather than guessed at.
 *  - Sessions older than `ttlMs`, or belonging to a different workspace, are
 *    still returned but flagged stale with reasons, so the UI can ask the user
 *    instead of silently dropping their work.
 *  - The last `maxHistory` saved envelopes are kept in a ring so a single bad
 *    save does not destroy the previous good session.
 *
 * No DOM, no globals: storage and clock are injected, which keeps this
 * testable under plain `node` and usable from any shell.
 */

export const RECOVERY_VERSION = 2;
export const DEFAULT_KEY = "apex.ui.session";
export const DEFAULT_TTL_MS = 12 * 60 * 60 * 1000;
export const MAX_HISTORY = 5;
export const VIEWS = Object.freeze(["chat", "tasks", "workspace", "editor", "diff", "terminal", "settings"]);

const DEFAULTS = Object.freeze({
  workspace: "",
  activeView: "chat",
  openFiles: [],
  activeFile: null,
  scroll: {},
  draft: "",
  model: "",
});

/** Minimal in-memory Storage adapter (same surface as localStorage). */
export class MemoryStorage {
  constructor(seed = {}) {
    this._map = new Map(Object.entries(seed));
  }
  getItem(key) {
    return this._map.has(key) ? this._map.get(key) : null;
  }
  setItem(key, value) {
    this._map.set(String(key), String(value));
  }
  removeItem(key) {
    this._map.delete(key);
  }
  key(index) {
    return [...this._map.keys()][index] ?? null;
  }
  get length() {
    return this._map.size;
  }
}

/** Stable stringify: object keys sorted at every depth, so checksums are stable. */
export function stableStringify(value) {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(",")}]`;
  const keys = Object.keys(value).sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${stableStringify(value[k])}`).join(",")}}`;
}

/** FNV-1a 32-bit, hex. Cheap integrity check, not a security primitive. */
export function checksum(text) {
  let hash = 0x811c9dc5;
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash.toString(16).padStart(8, "0");
}

function asString(value, fallback = "") {
  return typeof value === "string" ? value : fallback;
}

function asCount(value, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) && n >= 0 ? Math.floor(n) : fallback;
}

/**
 * Coerce anything into a state the UI can safely render.
 * Unknown views fall back, duplicates are dropped, scroll offsets are clamped
 * to non-negative integers for open files only, drafts are length-capped.
 */
export function normaliseState(raw, { maxDraftChars = 20000, maxOpenFiles = 200 } = {}) {
  const src = raw && typeof raw === "object" ? raw : {};
  const seen = new Set();
  const openFiles = [];
  if (Array.isArray(src.openFiles)) {
    for (const entry of src.openFiles) {
      const path = asString(entry).trim();
      if (!path || seen.has(path)) continue;
      seen.add(path);
      openFiles.push(path);
      if (openFiles.length >= maxOpenFiles) break;
    }
  }
  const activeFile = seen.has(asString(src.activeFile).trim())
    ? asString(src.activeFile).trim()
    : openFiles[0] ?? null;

  const scroll = {};
  if (src.scroll && typeof src.scroll === "object" && !Array.isArray(src.scroll)) {
    for (const path of openFiles) {
      if (Object.prototype.hasOwnProperty.call(src.scroll, path)) {
        scroll[path] = asCount(src.scroll[path], 0);
      }
    }
  }

  return {
    workspace: asString(src.workspace).trim(),
    activeView: VIEWS.includes(src.activeView) ? src.activeView : DEFAULTS.activeView,
    openFiles,
    activeFile,
    scroll,
    draft: asString(src.draft).slice(0, Math.max(0, maxDraftChars)),
    model: asString(src.model).trim(),
  };
}

/** V1 stored `tabs` (paths) in insertion order and no `scroll`. */
export function migrateEnvelope(envelope) {
  if (!envelope || typeof envelope !== "object") return null;
  const version = Number(envelope.version);
  if (!Number.isInteger(version) || version < 1) return null;
  if (version > RECOVERY_VERSION) return null; // written by a newer shell: refuse, do not guess
  let state = envelope.state && typeof envelope.state === "object" ? { ...envelope.state } : {};
  let from = null;
  if (version === 1) {
    const tabs = Array.isArray(state.tabs) ? state.tabs : [];
    state = {
      ...state,
      openFiles: Array.isArray(state.openFiles) && state.openFiles.length ? state.openFiles : tabs,
      scroll: state.scroll && typeof state.scroll === "object" ? state.scroll : {},
    };
    delete state.tabs;
    from = 1;
  }
  return { envelope: { ...envelope, version: RECOVERY_VERSION, state }, migratedFrom: from };
}

export class SessionRecovery {
  /**
   * @param {object} options
   * @param {Storage} [options.storage] localStorage-like adapter; omit for in-memory only
   * @param {string} [options.key]
   * @param {() => number} [options.now] injectable clock (ms)
   * @param {number} [options.ttlMs] session age after which a restore is flagged stale
   * @param {number} [options.maxDraftChars]
   * @param {number} [options.maxHistory] saved envelopes kept for rollback
   */
  constructor({
    storage = new MemoryStorage(),
    key = DEFAULT_KEY,
    now = () => Date.now(),
    ttlMs = DEFAULT_TTL_MS,
    maxDraftChars = 20000,
    maxHistory = MAX_HISTORY,
  } = {}) {
    if (!storage || typeof storage.getItem !== "function" || typeof storage.setItem !== "function") {
      throw new TypeError("SessionRecovery needs a storage adapter with getItem/setItem/removeItem");
    }
    this.storage = storage;
    this.key = key;
    this.now = now;
    this.ttlMs = Math.max(0, asCount(ttlMs, DEFAULT_TTL_MS));
    this.maxDraftChars = Math.max(0, asCount(maxDraftChars, 20000));
    this.maxHistory = Math.max(0, asCount(maxHistory, MAX_HISTORY));
    this._listeners = new Set();
    this._lastGood = null;
    this._writes = 0;
    this._reads = 0;
    this._rejections = 0;
  }

  get historyKey() {
    return `${this.key}.history`;
  }

  get stats() {
    return {
      version: RECOVERY_VERSION,
      saves: this._writes,
      restores: this._reads,
      rejections: this._rejections,
      hasSnapshot: this._lastGood !== null,
    };
  }

  // ---------------------------------------------------------------- listeners
  subscribe(listener) {
    if (typeof listener !== "function") throw new TypeError("listener must be a function");
    this._listeners.add(listener);
    return () => this._listeners.delete(listener);
  }

  _emit(event, payload) {
    for (const listener of [...this._listeners]) {
      try {
        listener(event, payload);
      } catch {
        // A broken observer must never break persistence.
      }
    }
  }

  // ---------------------------------------------------------------- writing
  _envelope(state) {
    const savedAt = this.now();
    const body = { version: RECOVERY_VERSION, savedAt, state };
    return { ...body, checksum: checksum(stableStringify(body)) };
  }

  /** Persist a raw state object. Returns the envelope actually stored. */
  save(rawState, { workspace } = {}) {
    const state = normaliseState(
      { ...rawState, workspace: workspace !== undefined ? workspace : rawState?.workspace },
      { maxDraftChars: this.maxDraftChars },
    );
    const envelope = this._envelope(state);
    this._pushHistory();
    this.storage.setItem(this.key, JSON.stringify(envelope));
    this._lastGood = envelope;
    this._writes += 1;
    this._emit("save", envelope);
    return envelope;
  }

  _pushHistory() {
    if (this.maxHistory <= 0) return;
    const raw = this.storage.getItem(this.key);
    if (!raw) return;
    let previous;
    try {
      previous = JSON.parse(raw);
    } catch {
      return;
    }
    let ring = [];
    try {
      const stored = JSON.parse(this.storage.getItem(this.historyKey) || "[]");
      if (Array.isArray(stored)) ring = stored;
    } catch {
      ring = [];
    }
    ring.push(previous);
    while (ring.length > this.maxHistory) ring.shift();
    this.storage.setItem(this.historyKey, JSON.stringify(ring));
  }

  clear() {
    this.storage.removeItem(this.key);
    this.storage.removeItem(this.historyKey);
    this._lastGood = null;
    this._emit("clear", null);
  }

  // ---------------------------------------------------------------- reading
  _parse(raw) {
    if (!raw) return { ok: false, reason: "empty" };
    let envelope;
    try {
      envelope = JSON.parse(raw);
    } catch {
      return { ok: false, reason: "corrupt_json" };
    }
    if (!envelope || typeof envelope !== "object") return { ok: false, reason: "corrupt_shape" };
    const body = { version: envelope.version, savedAt: envelope.savedAt, state: envelope.state };
    if (envelope.checksum !== checksum(stableStringify(body))) {
      return { ok: false, reason: "checksum_mismatch" };
    }
    const migrated = migrateEnvelope(envelope);
    if (!migrated) {
      const version = Number(envelope.version);
      return { ok: false, reason: version > RECOVERY_VERSION ? "future_version" : "unknown_version" };
    }
    return { ok: true, ...migrated };
  }

  /**
   * Restore the last session.
   * @returns {{ok: true, state, savedAt, ageMs, stale, reasons, migratedFrom}
   *          | {ok: false, reason: string, state: object}}
   */
  restore({ workspace } = {}) {
    const parsed = this._parse(this.storage.getItem(this.key));
    if (!parsed.ok) {
      if (parsed.reason !== "empty") this._rejections += 1;
      return { ok: false, reason: parsed.reason, state: normaliseState({}, { maxDraftChars: this.maxDraftChars }) };
    }
    const { envelope, migratedFrom } = parsed;
    const state = normaliseState(envelope.state, { maxDraftChars: this.maxDraftChars });
    const ageMs = Math.max(0, this.now() - asCount(envelope.savedAt, 0));
    const reasons = [];
    if (ageMs > this.ttlMs) reasons.push("expired");
    if (workspace && state.workspace && state.workspace !== workspace) reasons.push("workspace_mismatch");
    this._lastGood = { ...envelope, state };
    this._reads += 1;
    const result = {
      ok: true,
      state,
      savedAt: asCount(envelope.savedAt, 0),
      ageMs,
      stale: reasons.length > 0,
      reasons,
      migratedFrom: migratedFrom ?? null,
    };
    this._emit("restore", result);
    return result;
  }

  /** Previous envelopes, newest first. Corrupt entries are skipped. */
  snapshots() {
    let ring;
    try {
      ring = JSON.parse(this.storage.getItem(this.historyKey) || "[]");
    } catch {
      return [];
    }
    if (!Array.isArray(ring)) return [];
    const out = [];
    for (const envelope of ring) {
      const parsed = this._parse(JSON.stringify(envelope));
      if (parsed.ok) out.push({ envelope: parsed.envelope, state: normaliseState(parsed.envelope.state) });
    }
    return out.reverse();
  }

  /** Roll back to a saved snapshot by index (0 = most recent previous). */
  rollback(index = 0) {
    const snaps = this.snapshots();
    const pick = snaps[index];
    if (!pick) return { ok: false, reason: "no_snapshot" };
    const state = normaliseState(pick.state, { maxDraftChars: this.maxDraftChars });
    const envelope = this._envelope(state);
    this.storage.setItem(this.key, JSON.stringify(envelope));
    this._lastGood = envelope;
    this._writes += 1;
    this._emit("rollback", { index, envelope });
    return { ok: true, state, index };
  }

  /**
   * Crash recovery: return the last state known good in this process, or the
   * newest readable envelope on disk, or empty defaults. Always returns a
   * usable state.
   */
  recoverAfterCrash({ workspace } = {}) {
    if (this._lastGood && this._lastGood.state) {
      return { source: "memory", state: normaliseState(this._lastGood.state), stale: false, reasons: [] };
    }
    const restored = this.restore({ workspace });
    if (restored.ok) {
      return { source: "storage", state: restored.state, stale: restored.stale, reasons: restored.reasons };
    }
    const snaps = this.snapshots();
    if (snaps.length) {
      const state = normaliseState(snaps[0].state, { maxDraftChars: this.maxDraftChars });
      return { source: "snapshot", state, stale: false, reasons: [] };
    }
    return {
      source: "defaults",
      state: normaliseState({}, { maxDraftChars: this.maxDraftChars }),
      stale: false,
      reasons: [restored.reason],
    };
  }

  /** Human-readable one-liner for the shell's status bar. */
  describe(session = this.restore()) {
    if (!session.ok) return `no restorable session (${session.reason})`;
    const when = new Date(session.savedAt).toISOString();
    const age = Math.round(session.ageMs / 1000);
    const note = session.stale ? ` STALE(${session.reasons.join(",")})` : "";
    return `session from ${when}, ${age}s old, ${session.state.openFiles.length} file(s)${note}`;
  }
}
