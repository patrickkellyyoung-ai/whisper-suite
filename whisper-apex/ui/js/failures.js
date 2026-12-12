/**
 * APEX-140: Blocked tasks & failure evidence panel.
 *
 * A blocked task is only useful if the *evidence* and the *ask* travel with it.
 * "Something went wrong" wastes a human's time; "permission denied writing
 * /etc/hosts (stderr attached), needs an admin to grant write access" does not.
 *
 * This module is the data model behind that panel:
 *
 *  - `block(input)` records a task as blocked with a classified reason, a
 *    severity, the action the human must take, and evidence items. Blocking the
 *    same task again does not duplicate it: it bumps `attempts`, keeps the
 *    original `blockedAt` (so age is honest) and merges new evidence.
 *  - Evidence is bounded per task and de-duplicated by (kind, ref, excerpt),
 *    so a retry loop cannot bury the real failure in repeated lines.
 *  - `unblock(taskId, resolution)` keeps the task in the list as resolved with
 *    when/why, so the panel can show history instead of making it vanish.
 *  - `stale()` uses per-severity SLAs against an injected clock: the panel can
 *    escalate Critical blocks after 15 minutes while Low waits a day.
 *  - `summary()`, `groupByReason()`, `filter()` and `toPayload()` are pure
 *    derivations for the shell and for reporting to the server.
 *
 * No DOM, no timers, no globals.
 */

export const REASONS = Object.freeze([
  "permission",
  "dependency",
  "missing_info",
  "tool_error",
  "budget",
  "policy",
  "unknown",
]);
export const SEVERITIES = Object.freeze(["low", "medium", "high", "critical"]);
export const EVIDENCE_KINDS = Object.freeze(["log", "diagnostic", "artifact", "message", "command"]);
export const STATES = Object.freeze(["blocked", "resolved"]);

export const DEFAULT_SLA_MS = Object.freeze({
  critical: 15 * 60 * 1000,
  high: 60 * 60 * 1000,
  medium: 4 * 60 * 60 * 1000,
  low: 24 * 60 * 60 * 1000,
});

const DEFAULT_EVIDENCE_LIMIT = 20;

const ASKS = Object.freeze({
  permission: "grant the missing permission, then retry",
  dependency: "unblock or install the prerequisite, then retry",
  missing_info: "supply the missing detail and retry",
  tool_error: "check the tool output and retry once fixed",
  budget: "raise the budget or reduce the scope",
  policy: "decide whether the policy exception is allowed",
  unknown: "inspect the evidence and decide the next step",
});

function str(value, fallback = "") {
  return typeof value === "string" ? value : fallback;
}

function num(value, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) && n >= 0 ? n : fallback;
}

function pick(value, allowed, fallback) {
  return allowed.includes(value) ? value : fallback;
}

/** One piece of proof, normalised. Returns null when it carries nothing. */
export function normaliseEvidence(raw) {
  const src = raw && typeof raw === "object" ? raw : {};
  const kind = pick(src.kind, EVIDENCE_KINDS, "message");
  const ref = str(src.ref ?? src.path ?? src.source).trim();
  const excerpt = str(src.excerpt ?? src.text ?? src.message).trim().slice(0, 4000);
  if (!excerpt && !ref) return null;
  return {
    kind,
    ref: ref || null,
    excerpt,
    at: Number.isFinite(Number(src.at)) ? Number(src.at) : null,
  };
}

export class FailurePanelController {
  constructor({ now = () => Date.now(), evidenceLimit = DEFAULT_EVIDENCE_LIMIT, slaMs = null } = {}) {
    this.now = now;
    this.evidenceLimit = Math.max(1, num(evidenceLimit, DEFAULT_EVIDENCE_LIMIT));
    this.slaMs = { ...DEFAULT_SLA_MS, ...(slaMs && typeof slaMs === "object" ? slaMs : {}) };
    this.tasks = new Map();
    this._order = [];
  }

  get size() {
    return this._order.length;
  }

  /**
   * Record (or re-record) a blocked task.
   * @returns the stored task entry
   */
  block(input = {}) {
    const id = str(input.id ?? input.taskId ?? input.task_id).trim();
    if (!id) throw new TypeError("blocked task needs a non-empty id");
    const title = str(input.title).trim() || id;
    const reason = pick(input.reason, REASONS, "unknown");
    const severity = pick(input.severity, SEVERITIES, "medium");
    const detail = str(input.detail ?? input.message).trim();
    const ask = str(input.ask ?? input.requestedAction).trim() || ASKS[reason];
    const now = this.now();

    let entry = this.tasks.get(id);
    if (!entry) {
      entry = {
        id,
        title,
        reason,
        severity,
        detail,
        ask,
        attempts: 0,
        state: "blocked",
        blockedAt: now,
        updatedAt: now,
        resolvedAt: null,
        resolution: null,
        evidence: [],
        evidenceDropped: 0,
      };
      this.tasks.set(id, entry);
      this._order.push(id);
    } else {
      if (entry.state === "resolved") {
        // Re-blocked after a resolution: a new block window, previous history kept in evidence.
        entry.state = "blocked";
        entry.blockedAt = now;
        entry.resolvedAt = null;
        entry.resolution = null;
      }
      entry.title = title || entry.title;
      entry.reason = reason;
      entry.severity = severity;
      entry.detail = detail || entry.detail;
      entry.ask = ask || entry.ask;
      entry.updatedAt = now;
    }
    entry.attempts += 1;
    for (const item of Array.isArray(input.evidence) ? input.evidence : []) {
      this.addEvidence(id, item);
    }
    return entry;
  }

  addEvidence(taskId, raw) {
    const entry = this.tasks.get(taskId);
    if (!entry) return null;
    const item = normaliseEvidence(raw);
    if (!item) return entry.evidence;
    const duplicate = entry.evidence.some(
      (e) => e.kind === item.kind && e.ref === item.ref && e.excerpt === item.excerpt,
    );
    if (!duplicate) {
      entry.evidence.push({ ...item, at: item.at ?? this.now() });
      while (entry.evidence.length > this.evidenceLimit) {
        entry.evidence.shift();
        entry.evidenceDropped += 1;
      }
    }
    entry.updatedAt = this.now();
    return entry.evidence;
  }

  unblock(taskId, resolution = "resolved") {
    const entry = this.tasks.get(taskId);
    if (!entry || entry.state === "resolved") return null;
    entry.state = "resolved";
    entry.resolution = str(resolution).trim() || "resolved";
    entry.resolvedAt = this.now();
    entry.updatedAt = entry.resolvedAt;
    return entry;
  }

  get(taskId) {
    return this.tasks.get(taskId) ?? null;
  }

  /** Tasks still blocked, oldest first. */
  blocked() {
    return this._order
      .map((id) => this.tasks.get(id))
      .filter((t) => t.state === "blocked")
      .sort((a, b) => a.blockedAt - b.blockedAt || a.id.localeCompare(b.id));
  }

  resolved() {
    return this._order
      .map((id) => this.tasks.get(id))
      .filter((t) => t.state === "resolved");
  }

  /** Blocked tasks whose per-severity SLA has elapsed. */
  stale() {
    const now = this.now();
    return this.blocked().filter((t) => now - t.blockedAt >= num(this.slaMs[t.severity], DEFAULT_SLA_MS.medium));
  }

  filter({ reason = null, severity = null, state = "blocked", query = "" } = {}) {
    const q = str(query).trim().toLowerCase();
    return this._order
      .map((id) => this.tasks.get(id))
      .filter((t) => {
        if (state && t.state !== state) return false;
        if (reason && t.reason !== reason) return false;
        if (severity && t.severity !== severity) return false;
        if (!q) return true;
        return (
          t.id.toLowerCase().includes(q) ||
          t.title.toLowerCase().includes(q) ||
          t.detail.toLowerCase().includes(q) ||
          t.evidence.some((e) => (e.excerpt + " " + (e.ref ?? "")).toLowerCase().includes(q))
        );
      });
  }

  groupByReason() {
    const groups = {};
    for (const reason of REASONS) groups[reason] = [];
    for (const task of this.blocked()) groups[task.reason].push(task.id);
    return groups;
  }

  /** The single most urgent blocked task, or null. */
  next() {
    const rank = { critical: 0, high: 1, medium: 2, low: 3 };
    return this.blocked().sort(
      (a, b) => rank[a.severity] - rank[b.severity] || a.blockedAt - b.blockedAt || a.id.localeCompare(b.id),
    )[0] ?? null;
  }

  summary() {
    const blocked = this.blocked();
    const bySeverity = { low: 0, medium: 0, high: 0, critical: 0 };
    for (const t of blocked) bySeverity[t.severity] += 1;
    const evidence = blocked.reduce((n, t) => n + t.evidence.length, 0);
    const oldest = blocked[0] ?? null;
    const next = this.next();
    return {
      total: this.size,
      blocked: blocked.length,
      resolved: this.resolved().length,
      bySeverity,
      byReason: this.groupByReason(),
      evidence,
      stale: this.stale().length,
      oldestId: oldest ? oldest.id : null,
      oldestAgeMs: oldest ? Math.max(0, this.now() - oldest.blockedAt) : 0,
      nextId: next ? next.id : null,
      nextAsk: next ? next.ask : null,
    };
  }

  /** Compact payload for the server / test receipt. */
  toPayload() {
    return {
      generatedAt: this.now(),
      blocked: this.blocked().map((t) => ({
        id: t.id,
        title: t.title,
        reason: t.reason,
        severity: t.severity,
        attempts: t.attempts,
        blockedAt: t.blockedAt,
        ask: t.ask,
        evidence: t.evidence.map((e) => ({ ...e })),
      })),
      resolved: this.resolved().map((t) => ({
        id: t.id,
        resolution: t.resolution,
        resolvedAt: t.resolvedAt,
      })),
      summary: this.summary(),
    };
  }
}
