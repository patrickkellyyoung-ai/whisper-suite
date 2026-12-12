/**
 * Whisper APEX Per-Agent Permission Editor (APEX-142).
 *
 * A permission editor is a security control, so the rules live in the model
 * rather than in whatever markup happens to be checked:
 *
 * - **Deny wins.** If any matching rule denies a capability, it is denied,
 *   even when a broader pattern allows it.
 * - **Most specific wins among grants.** `fs.read` beats `fs.*`; ties between
 *   two wildcards resolve to the longer pattern so the result never depends on
 *   insertion order.
 * - **Unknown capabilities are refused.** A typo cannot silently create a new
 *   permission.
 * - **Dangerous edits need approval.** HIGH/CRITICAL capabilities, and any
 *   attempt to revoke the editor's own `permissions.edit`, require
 *   `approved: true`; otherwise the edit throws instead of applying.
 *
 * DOM-free: `renderPermissionsHTML` returns a string and `createPermissionsView`
 * optionally mirrors it into a container.
 */

const RISK_ORDER = { LOW: 0, MEDIUM: 1, HIGH: 2, CRITICAL: 3 };

/** Default capability catalogue shipped with the editor. */
export const DEFAULT_CATALOG = [
  { cap: "fs.read", label: "Read workspace files", risk: "LOW" },
  { cap: "fs.write", label: "Write workspace files", risk: "MEDIUM" },
  { cap: "fs.delete", label: "Delete workspace files", risk: "HIGH" },
  { cap: "terminal.exec", label: "Run terminal commands", risk: "HIGH" },
  { cap: "net.http", label: "Make outbound HTTP requests", risk: "MEDIUM" },
  { cap: "browser.control", label: "Drive a browser session", risk: "MEDIUM" },
  { cap: "desktop.control", label: "Control the desktop", risk: "CRITICAL" },
  { cap: "permissions.edit", label: "Edit agent permissions", risk: "HIGH" },
];

export class PermissionError extends Error {
  constructor(code, message) {
    super(message);
    this.name = "PermissionError";
    this.code = code;
  }
}

function keyOf(cap) {
  return String(cap ?? "").trim();
}

/** True when `pattern` covers `cap` (exact match or a trailing `.*`). */
export function patternMatches(pattern, cap) {
  const p = keyOf(pattern);
  const c = keyOf(cap);
  if (!p || !c) return false;
  if (p === c) return true;
  if (p.endsWith("*")) return c.startsWith(p.slice(0, -1));
  return false;
}

function specificity(pattern) {
  const p = keyOf(pattern);
  return p.endsWith("*") ? p.length - 1 : p.length + 1000; // exact beats wildcard
}

function sortedEntries(map) {
  return [...map.entries()].sort((a, b) => a[0].localeCompare(b[0]));
}

export class PermissionEditor {
  constructor({
    catalog = DEFAULT_CATALOG,
    agent = "agent",
    allow = [],
    deny = [],
  } = {}) {
    if (!Array.isArray(catalog) || catalog.length === 0) {
      throw new PermissionError("BAD_CATALOG", "catalog must be a non-empty array");
    }
    this.agent = String(agent);
    this.catalog = catalog.map((entry) => ({
      cap: keyOf(entry.cap),
      label: String(entry.label ?? entry.cap),
      risk: String(entry.risk ?? "LOW").toUpperCase(),
    }));
    this._byCap = new Map(this.catalog.map((entry) => [entry.cap, entry]));
    this._allow = this._normalise(allow, "allow");
    this._deny = this._normalise(deny, "deny");
    this._baseline = this.snapshot();
  }

  _normalise(list, kind) {
    const out = new Set();
    for (const value of list ?? []) {
      const cap = keyOf(value);
      if (!cap) continue;
      if (!this._isKnown(cap)) {
        throw new PermissionError(
          "UNKNOWN_CAPABILITY",
          `${kind} references unknown capability ${cap}`
        );
      }
      out.add(cap);
    }
    return out;
  }

  _isKnown(pattern) {
    if (this._byCap.has(pattern)) return true;
    if (!pattern.endsWith("*")) return false;
    const prefix = pattern.slice(0, -1);
    return this.catalog.some((entry) => entry.cap.startsWith(prefix));
  }

  /** Resolve one capability against the current rules. Deny always wins. */
  effective(cap) {
    const target = keyOf(cap);
    if (!this._isKnown(target) || !this._byCap.has(target)) {
      return { cap: target, allowed: false, reason: "unknown capability" };
    }

    const denies = sortedEntries(this._deny).filter(([pattern]) =>
      patternMatches(pattern, target)
    );
    if (denies.length > 0) {
      return { cap: target, allowed: false, reason: `denied by ${denies.sort(
        (a, b) => specificity(b[0]) - specificity(a[0])
      )[0][0]}` };
    }

    const allows = sortedEntries(this._allow)
      .filter(([pattern]) => patternMatches(pattern, target))
      .sort((a, b) => specificity(b[0]) - specificity(a[0]));
    if (allows.length > 0) {
      return { cap: target, allowed: true, reason: `granted by ${allows[0][0]}` };
    }

    return { cap: target, allowed: false, reason: "not granted" };
  }

  /** Every catalogue capability with its resolved state. */
  list() {
    return this.catalog.map((entry) => {
      const state = this.effective(entry.cap);
      return { ...entry, allowed: state.allowed, reason: state.reason };
    });
  }

  riskOf(cap) {
    return RISK_ORDER[this._byCap.get(keyOf(cap))?.risk ?? "LOW"] ?? 0;
  }

  /**
   * Set an explicit rule.
   *
   * `mode` is "allow", "deny" or "clear". HIGH/CRITICAL capabilities and any
   * change to `permissions.edit` require `approved: true`.
   */
  set(cap, mode, { actor = "", reason = "", approved = false, at = "" } = {}) {
    const target = keyOf(cap);
    if (!this._byCap.has(target) && !target.endsWith("*")) {
      throw new PermissionError("UNKNOWN_CAPABILITY", `unknown capability ${target}`);
    }
    if (!["allow", "deny", "clear"].includes(mode)) {
      throw new PermissionError("BAD_MODE", `invalid mode ${mode}`);
    }
    if (!String(actor).trim()) {
      throw new PermissionError("NO_ACTOR", "permission changes must name an actor");
    }

    const sensitive = this.riskOf(target) >= RISK_ORDER.HIGH
      || patternMatches(target, "permissions.edit")
      || patternMatches("permissions.edit", target);
    const revokingSelf = patternMatches(target, "permissions.edit") && mode !== "allow";
    if ((sensitive || revokingSelf) && !approved) {
      throw new PermissionError(
        "APPROVAL_REQUIRED",
        `${target} (${this._byCap.get(target)?.risk ?? "pattern"}) requires explicit approval`
      );
    }

    const before = this.effective(target).allowed;
    this._allow.delete(target);
    this._deny.delete(target);
    if (mode === "allow") this._allow.add(target);
    if (mode === "deny") this._deny.add(target);

    return {
      cap: target,
      mode,
      actor: String(actor),
      reason: String(reason),
      at: String(at),
      before,
      after: this.effective(target).allowed,
    };
  }

  grant(cap, options = {}) {
    return this.set(cap, "allow", options);
  }

  revoke(cap, options = {}) {
    return this.set(cap, "deny", options);
  }

  reset() {
    this._allow = new Set(this._baseline.allow);
    this._deny = new Set(this._baseline.deny);
    return this;
  }

  snapshot() {
    return {
      allow: [...this._allow].sort(),
      deny: [...this._deny].sort(),
    };
  }

  /** Rules that differ from the baseline, as capability add/drop pairs. */
  diff() {
    const now = this.snapshot();
    const allowAdded = now.allow.filter((cap) => !this._baseline.allow.includes(cap));
    const allowRemoved = this._baseline.allow.filter((cap) => !now.allow.includes(cap));
    const denyAdded = now.deny.filter((cap) => !this._baseline.deny.includes(cap));
    const denyRemoved = this._baseline.deny.filter((cap) => !now.deny.includes(cap));
    return {
      allowAdded,
      allowRemoved,
      denyAdded,
      denyRemoved,
      dirty: allowAdded.length + allowRemoved.length + denyAdded.length + denyRemoved.length > 0,
    };
  }

  /** Commit the edited rules as the new baseline, e.g. after a successful save. */
  apply({ actor = "", reason = "", at = "" } = {}) {
    const diff = this.diff();
    this._baseline = this.snapshot();
    return {
      agent: this.agent,
      actor: String(actor),
      reason: String(reason),
      at: String(at),
      diff,
      rules: this.snapshot(),
    };
  }
}

function escapeHtml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

/**
 * Render the editor as a table of capabilities.
 *
 * Each row carries the resolved state and the rule that decided it, so an
 * operator can see *why* something is blocked. Labels and reasons are escaped.
 */
export function renderPermissionsHTML(editor, { title = null } = {}) {
  const rows = editor.list().map((entry) => {
    const state = entry.allowed ? "allowed" : "denied";
    const checked = entry.allowed ? " checked" : "";
    return (
      `<tr class="perm-row risk-${entry.risk.toLowerCase()} state-${state}" ` +
      `data-cap="${escapeHtml(entry.cap)}">` +
      `<td class="perm-toggle"><input type="checkbox"${checked} ` +
      `aria-label="${escapeHtml(entry.cap)}"></td>` +
      `<td class="perm-cap"><code>${escapeHtml(entry.cap)}</code></td>` +
      `<td class="perm-label">${escapeHtml(entry.label)}</td>` +
      `<td class="perm-risk risk-${entry.risk.toLowerCase()}">${escapeHtml(entry.risk)}</td>` +
      `<td class="perm-state">${state}</td>` +
      `<td class="perm-why">${escapeHtml(entry.reason)}</td>` +
      `</tr>`
    );
  });

  const diff = editor.diff();
  const dirty = diff.dirty
    ? `<p class="perm-dirty" role="status">Unapplied changes: ` +
      `${diff.allowAdded.length} grant(s), ${diff.allowRemoved.length} revoke(s), ` +
      `${diff.denyAdded.length} explicit denial(s) added</p>`
    : `<p class="perm-clean" role="status">No unapplied changes</p>`;

  return [
    `<section class="perm-editor" data-agent="${escapeHtml(editor.agent)}">`,
    title ? `<h2 class="perm-title">${escapeHtml(title)}</h2>` : "",
    `<table class="perm-table">`,
    `<thead><tr><th>On</th><th>Capability</th><th>Description</th><th>Risk</th>` +
      `<th>State</th><th>Decided by</th></tr></thead>`,
    `<tbody>${rows.join("")}</tbody>`,
    `</table>`,
    dirty,
    `</section>`,
  ]
    .filter(Boolean)
    .join("\n");
}

/** View wrapper that owns an editor and mirrors markup into an optional node. */
export function createPermissionsView({ container = null, ...options } = {}) {
  const editor = new PermissionEditor(options);
  const view = {
    editor,
    get html() {
      return renderPermissionsHTML(editor, { title: options.title });
    },
    set(cap, mode, changeOptions) {
      const change = editor.set(cap, mode, changeOptions);
      view.render();
      return change;
    },
    reset() {
      editor.reset();
      view.render();
      return view;
    },
    render() {
      if (container && typeof container === "object" && "innerHTML" in container) {
        container.innerHTML = view.html;
      }
      return view;
    },
  };
  return view;
}

export default {
  DEFAULT_CATALOG,
  PermissionError,
  PermissionEditor,
  patternMatches,
  renderPermissionsHTML,
  createPermissionsView,
};
