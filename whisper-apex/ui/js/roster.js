/**
 * Whisper APEX Active Agent Roster Visualization.
 */

export function summarizeRoster(agents = []) {
  const list = Array.isArray(agents) ? agents : [];
  let active = 0;
  let idle = 0;
  let offline = 0;

  for (const a of list) {
    const s = String(a.status || "idle").toLowerCase();
    if (s === "working" || s === "active" || s === "running") active += 1;
    else if (s === "offline" || s === "stopped") offline += 1;
    else idle += 1;
  }
  return { total: list.length, active, idle, offline };
}

export function renderRosterHTML(agents = []) {
  const summary = summarizeRoster(agents);
  const cards = (Array.isArray(agents) ? agents : [])
    .map(
      (a) => `
      <div class="roster-card status-${String(a.status || "idle")}" data-agent="${String(a.name || "")}">
        <div class="agent-name">${String(a.name || "Unknown")}</div>
        <div class="agent-role">${String(a.role || "worker")}</div>
        <div class="agent-ticket">${String(a.ticket || "—")}</div>
        <span class="agent-status">${String(a.status || "idle")}</span>
      </div>`
    )
    .join("\n");

  return `
    <section class="agent-roster">
      <div class="roster-summary">Active: ${summary.active} | Idle: ${summary.idle} | Offline: ${summary.offline}</div>
      <div class="roster-grid">${cards}</div>
    </section>
  `.trim();
}
