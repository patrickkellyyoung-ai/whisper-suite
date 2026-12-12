/**
 * Whisper APEX Privileged Action Approval Queue UI.
 */

export function decideApproval(queue = [], approvalId, decision, reason = "") {
  const norm = String(decision || "").toLowerCase();
  if (norm !== "approved" && norm !== "rejected") {
    throw new Error(`Invalid decision: ${decision}`);
  }
  return (Array.isArray(queue) ? queue : []).map((item) =>
    item.id === approvalId
      ? { ...item, status: norm, decision_reason: String(reason || "") }
      : item
  );
}

export function renderApprovalQueueHTML(queue = []) {
  const pending = (Array.isArray(queue) ? queue : []).filter(
    (item) => String(item.status || "pending").toLowerCase() === "pending"
  );
  const cards = pending
    .map(
      (item) => `
      <div class="approval-card risk-${String(item.risk || "high")}" data-id="${String(item.id)}">
        <div class="approval-title">${String(item.action || "Privileged Action")}</div>
        <div class="approval-target">${String(item.target || "")}</div>
        <div class="approval-actions">
          <button data-decision="approved" data-id="${String(item.id)}">Approve</button>
          <button data-decision="rejected" data-id="${String(item.id)}">Reject</button>
        </div>
      </div>`
    )
    .join("\n");

  return `
    <section class="approval-queue">
      <div class="approval-count">Pending Approvals: ${pending.length}</div>
      <div class="approval-list">${cards}</div>
    </section>
  `.trim();
}
