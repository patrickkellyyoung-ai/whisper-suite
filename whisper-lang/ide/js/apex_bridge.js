(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.WhisperApexBridge = factory();
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  class ApexConnector {
    constructor(options = {}) {
      this.endpoint = options.endpoint || "http://127.0.0.1:8787/apex";
      this.fetchImpl = options.fetchImpl || (typeof fetch === "function" ? fetch.bind(globalThis) : null);
      this.online = false;
    }

    async ping() {
      if (!this.fetchImpl) {
        this.online = false;
        return { online: false, reason: "fetch_unavailable" };
      }
      try {
        const res = await this.fetchImpl(`${this.endpoint}/health`, { method: "GET" });
        this.online = Boolean(res && res.ok);
        return { online: this.online, status: res ? res.status : 0 };
      } catch (err) {
        this.online = false;
        return { online: false, reason: err.message || "offline" };
      }
    }

    async submitEvent(eventName, payload = {}) {
      if (!this.fetchImpl) {
        return { sent: false, offline: true };
      }
      try {
        const res = await this.fetchImpl(`${this.endpoint}/events`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ event: eventName, payload }),
        });
        this.online = Boolean(res && res.ok);
        return { sent: this.online, offline: !this.online };
      } catch (err) {
        this.online = false;
        return { sent: false, offline: true, error: err.message };
      }
    }
  }

  return { ApexConnector };
});
