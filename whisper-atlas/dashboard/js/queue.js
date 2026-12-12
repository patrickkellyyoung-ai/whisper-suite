/**
 * ATLAS-262: Active Requests & Batch Queue live monitor.
 * Displays active/queued requests with a one-click per-request Cancel button
 * that terminates only the target request.
 */

export class QueueMonitorController {
  constructor(options = {}) {
    this.fetchImpl = options.fetchImpl || (typeof fetch !== "undefined" ? fetch.bind(globalThis) : null);
    this.requests = [];
  }

  setRequests(items) {
    this.requests = Array.isArray(items) ? items.map((r) => ({ ...r })) : [];
    return this.requests;
  }

  async cancelRequest(requestId) {
    if (!this.fetchImpl) {
      throw new Error("fetch implementation required");
    }
    const res = await this.fetchImpl(`/api/requests/${encodeURIComponent(requestId)}/cancel`, {
      method: "POST",
    });
    if (!res.ok) {
      throw new Error(`Cancel failed for ${requestId}: ${res.status}`);
    }
    this.requests = this.requests.filter((r) => r.id !== requestId);
    return await res.json();
  }
}
