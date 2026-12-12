/**
 * Agent activity and tool-call timeline for the Whisper APEX dashboard.
 *
 * Events may use the runtime's snake_case or the dashboard's camelCase field
 * names. The module normalizes those shapes, keeps a bounded live history,
 * supports filtering, and renders escaped HTML for ordinary DOM containers.
 */

const DEFAULT_LIMIT = 500;

function text(value, fallback = "") {
  if (value === null || value === undefined) return fallback;
  if (typeof value === "string") return value.trim() || fallback;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return fallback;
}

function firstText(object, keys, fallback = "") {
  for (const key of keys) {
    const result = text(object?.[key]);
    if (result) return result;
  }
  return fallback;
}

function timestampValue(event) {
  const raw = firstText(event, ["timestamp", "occurred_at", "occurredAt", "created_at", "createdAt", "at"]);
  if (!raw) return { value: "", epoch: Number.NEGATIVE_INFINITY };
  const date = new Date(raw);
  if (Number.isNaN(date.getTime())) return { value: raw, epoch: Number.NEGATIVE_INFINITY };
  return { value: date.toISOString(), epoch: date.getTime() };
}

function statusClass(status) {
  const value = String(status || "info").toLowerCase().replace(/[^a-z0-9_-]/g, "-");
  if (["error", "failed", "failure", "denied"].includes(value)) return "failed";
  if (["running", "started", "active", "pending"].includes(value)) return "active";
  if (["success", "completed", "complete", "done", "ok"].includes(value)) return "completed";
  return "info";
}

/** Return one stable, display-safe event shape. */
export function normalizeActivityEvent(event, index = 0) {
  if (!event || typeof event !== "object" || Array.isArray(event)) {
    throw new TypeError("timeline event must be an object");
  }
  const type = firstText(event, ["type", "event_type", "eventType", "kind", "action"], "activity");
  const tool = firstText(event, ["tool", "tool_name", "toolName", "name"]);
  const error = firstText(event, ["error", "error_message", "errorMessage"]);
  const status = firstText(event, ["status", "state"], error ? "failed" : "info");
  const stamp = timestampValue(event);
  const message = firstText(event, ["summary", "message", "description", "content", "output"],
    tool ? `${type}: ${tool}` : type);
  return {
    id: firstText(event, ["id", "event_id", "eventId"], `activity-${index}`),
    type,
    agent: firstText(event, ["agent", "agent_name", "agentName", "worker"], "Unknown agent"),
    tool,
    status,
    statusClass: statusClass(status || (error ? "failed" : "info")),
    message,
    error,
    timestamp: stamp.value,
    epoch: stamp.epoch,
    sequence: index,
  };
}

/** Summarize activity, tool calls, failures, in-flight events, and agents. */
export function summarizeTimeline(events = []) {
  const normalized = (Array.isArray(events) ? events : []).map(normalizeActivityEvent);
  const agents = new Set(normalized.filter((item) => item.agent !== "Unknown agent").map((item) => item.agent));
  return {
    total: normalized.length,
    toolCalls: normalized.filter((item) => item.tool || /tool[_ -]?call/i.test(item.type)).length,
    failed: normalized.filter((item) => item.statusClass === "failed").length,
    active: normalized.filter((item) => item.statusClass === "active").length,
    agents: agents.size,
    latest: normalized.reduce((latest, item) => Math.max(latest, item.epoch), Number.NEGATIVE_INFINITY),
  };
}

/** Filter and sort newest-first; invalid or absent timestamps remain last. */
export function filterTimelineEvents(events = [], options = {}) {
  const source = Array.isArray(events) ? events : [];
  const agent = text(options.agent).toLowerCase();
  const type = text(options.type).toLowerCase();
  const status = text(options.status).toLowerCase();
  const query = text(options.query).toLowerCase();
  const since = options.since ? new Date(options.since).getTime() : Number.NEGATIVE_INFINITY;
  const limit = Number.isInteger(options.limit) && options.limit >= 0 ? options.limit : source.length;
  return source
    .map((event, index) => normalizeActivityEvent(event, index))
    .filter((item) => !agent || item.agent.toLowerCase() === agent)
    .filter((item) => !type || item.type.toLowerCase() === type)
    .filter((item) => !status || item.status.toLowerCase() === status)
    .filter((item) => !query || `${item.agent} ${item.type} ${item.tool} ${item.message} ${item.error}`.toLowerCase().includes(query))
    .filter((item) => !Number.isFinite(since) || item.epoch >= since)
    .sort((a, b) => b.epoch - a.epoch || b.sequence - a.sequence)
    .slice(0, limit);
}

function escapeHTML(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[character]);
}

function formatTime(value) {
  if (!value) return "Time unavailable";
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

/** Render a semantic, XSS-safe activity panel. */
export function renderTimelineHTML(events = [], options = {}) {
  const visible = filterTimelineEvents(events, options);
  const summary = summarizeTimeline(visible);
  const rows = visible.map((item) => {
    const details = item.error
      ? `<p class="timeline-error">${escapeHTML(item.error)}</p>`
      : "";
    const time = item.timestamp
      ? `<time datetime="${escapeHTML(item.timestamp)}">${escapeHTML(formatTime(item.timestamp))}</time>`
      : `<span class="timeline-time">${escapeHTML(formatTime(item.timestamp))}</span>`;
    const tool = item.tool ? `<span class="timeline-tool">${escapeHTML(item.tool)}</span>` : "";
    return `<li class="timeline-event status-${item.statusClass}" data-event-id="${escapeHTML(item.id)}" data-event-type="${escapeHTML(item.type)}">
      <span class="timeline-marker" aria-hidden="true"></span>
      <div class="timeline-event-body">
        <div class="timeline-event-heading"><strong>${escapeHTML(item.message)}</strong><span class="timeline-status">${escapeHTML(item.status)}</span></div>
        <div class="timeline-event-meta"><span class="timeline-agent">${escapeHTML(item.agent)}</span>${tool}${time}</div>
        ${details}
      </div>
    </li>`;
  }).join("\n");
  const empty = visible.length ? "" : `<li class="timeline-empty">No activity to display.</li>`;
  return `<section class="activity-timeline" aria-label="Agent activity timeline" aria-live="polite">
    <header class="timeline-header"><h2>Activity</h2><p>${summary.total} events · ${summary.toolCalls} tool calls · ${summary.failed} failed · ${summary.active} active · ${summary.agents} agents</p></header>
    <ol class="timeline-list">${rows}${empty}</ol>
  </section>`;
}

/** Render activity into a DOM-like container and return the visible summary. */
export function mountTimeline(container, events = [], options = {}) {
  if (!container || !("innerHTML" in container)) {
    throw new TypeError("timeline container must expose innerHTML");
  }
  const visible = filterTimelineEvents(events, options);
  container.innerHTML = renderTimelineHTML(visible);
  return summarizeTimeline(visible);
}

/** Bounded in-memory activity history with subscriptions for live updates. */
export class ActivityTimelineStore {
  constructor({ maxEvents = DEFAULT_LIMIT } = {}) {
    if (!Number.isInteger(maxEvents) || maxEvents < 1) {
      throw new RangeError("maxEvents must be a positive integer");
    }
    this.maxEvents = maxEvents;
    this._events = [];
    this._listeners = new Set();
    this._sequence = 0;
  }

  add(event) {
    const item = normalizeActivityEvent(event, this._sequence++);
    const existing = this._events.findIndex((current) => current.id === item.id);
    if (existing >= 0) this._events.splice(existing, 1);
    this._events.push({ ...event, id: item.id });
    if (this._events.length > this.maxEvents) {
      this._events.splice(0, this._events.length - this.maxEvents);
    }
    this._notify();
    return item.id;
  }

  addMany(events) {
    if (!Array.isArray(events)) throw new TypeError("events must be an array");
    for (const event of events) this.add(event);
    return this._events.length;
  }

  snapshot(options = {}) {
    return filterTimelineEvents(this._events, options);
  }

  subscribe(listener) {
    if (typeof listener !== "function") throw new TypeError("listener must be a function");
    this._listeners.add(listener);
    listener(this.snapshot());
    return () => this._listeners.delete(listener);
  }

  clear() {
    this._events = [];
    this._notify();
  }

  _notify() {
    const snapshot = this.snapshot();
    for (const listener of this._listeners) listener(snapshot);
  }
}

function runSelfSmoke() {
  const events = [
    { id: "tool-1", type: "tool_call", agent: "smoke-agent", tool_name: "search", status: "completed", timestamp: "2026-01-01T00:00:00Z", message: "search done" },
    { id: "failed-1", type: "agent_error", agent: "smoke-agent", status: "failed", timestamp: "2026-01-01T00:01:00Z", error: "offline failure" },
  ];
  const html = renderTimelineHTML(events);
  const store = new ActivityTimelineStore({ maxEvents: 1 });
  store.add(events[0]);
  store.add(events[1]);
  if (!html.includes("2 events") || !html.includes("offline failure") || store.snapshot().length !== 1) {
    throw new Error("timeline self-smoke failed");
  }
  console.log("APEX138_TIMELINE_PASS");
}

if (typeof process !== "undefined" && process.argv?.[1]) {
  const scriptPath = process.argv[1].replace(/\\/g, "/").toLowerCase();
  const modulePath = decodeURIComponent(import.meta.url.replace(/^file:\/\//i, "")).toLowerCase();
  if (modulePath === scriptPath || modulePath.endsWith(`/${scriptPath.split("/").pop()}`)) runSelfSmoke();
}
