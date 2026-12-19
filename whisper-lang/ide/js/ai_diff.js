/**
 * APEX-assisted code edits with user-approved diff preview for Whisper IDE.
 * Works in both browser (ESM/global) and Node.js test environments.
 */

export function computeLineDiff(originalText, proposedText) {
  const oldLines = String(originalText ?? "").split(/\r?\n/);
  const newLines = String(proposedText ?? "").split(/\r?\n/);
  const m = oldLines.length;
  const n = newLines.length;

  // LCS DP table
  const dp = Array.from({ length: m + 1 }, () => new Array(n + 1).fill(0));
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      if (oldLines[i] === newLines[j]) {
        dp[i][j] = 1 + dp[i + 1][j + 1];
      } else {
        dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1]);
      }
    }
  }

  const hunks = [];
  let i = 0;
  let j = 0;
  while (i < m && j < n) {
    if (oldLines[i] === newLines[j]) {
      hunks.push({ type: "equal", line: oldLines[i], oldLineNo: i + 1, newLineNo: j + 1 });
      i++;
      j++;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      hunks.push({ type: "remove", line: oldLines[i], oldLineNo: i + 1, newLineNo: null });
      i++;
    } else {
      hunks.push({ type: "add", line: newLines[j], oldLineNo: null, newLineNo: j + 1 });
      j++;
    }
  }
  while (i < m) {
    hunks.push({ type: "remove", line: oldLines[i], oldLineNo: i + 1, newLineNo: null });
    i++;
  }
  while (j < n) {
    hunks.push({ type: "add", line: newLines[j], oldLineNo: null, newLineNo: j + 1 });
    j++;
  }
  return hunks;
}

export function formatUnifiedDiff(filePath, originalText, proposedText) {
  const hunks = computeLineDiff(originalText, proposedText);
  const lines = [`--- a/${filePath}`, `+++ b/${filePath}`];
  for (const h of hunks) {
    if (h.type === "equal") lines.push(` ${h.line}`);
    else if (h.type === "remove") lines.push(`-${h.line}`);
    else if (h.type === "add") lines.push(`+${h.line}`);
  }
  return lines.join("\n");
}

export class AiDiffManager {
  constructor() {
    this._proposals = new Map();
    this._seq = 0;
  }

  proposeEdit({ filePath, originalText, proposedText, reason = "" }) {
    if (!filePath) throw new Error("filePath is required");
    const id = `edit_${++this._seq}`;
    const hunks = computeLineDiff(originalText, proposedText);
    const additions = hunks.filter((h) => h.type === "add").length;
    const deletions = hunks.filter((h) => h.type === "remove").length;
    const proposal = {
      id,
      filePath,
      originalText,
      proposedText,
      reason,
      hunks,
      diffText: formatUnifiedDiff(filePath, originalText, proposedText),
      stats: { additions, deletions },
      status: "pending",
    };
    this._proposals.set(id, proposal);
    return proposal;
  }

  approveEdit(proposalId, applyFn) {
    const proposal = this._proposals.get(proposalId);
    if (!proposal) throw new Error(`Unknown proposal: ${proposalId}`);
    if (proposal.status !== "pending") {
      throw new Error(`Proposal ${proposalId} is already ${proposal.status}`);
    }
    if (typeof applyFn !== "function") {
      throw new Error("applyFn must be a function");
    }
    applyFn(proposal.filePath, proposal.proposedText);
    proposal.status = "applied";
    return proposal;
  }

  rejectEdit(proposalId, reason = "user rejected") {
    const proposal = this._proposals.get(proposalId);
    if (!proposal) throw new Error(`Unknown proposal: ${proposalId}`);
    if (proposal.status !== "pending") {
      throw new Error(`Proposal ${proposalId} is already ${proposal.status}`);
    }
    proposal.status = "rejected";
    proposal.rejectReason = reason;
    return proposal;
  }

  listPending() {
    return Array.from(this._proposals.values()).filter((p) => p.status === "pending");
  }
}
