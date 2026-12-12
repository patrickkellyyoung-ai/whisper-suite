(function (root) {
  "use strict";

  function count(value, name) {
    if (!Number.isSafeInteger(value) || value < 0) {
      throw new Error(name + " must be a non-negative safe integer.");
    }
    return value;
  }

  function escape(value) {
    return String(value).replace(/[&<>"']/g, char => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    })[char]);
  }

  function format(snapshot) {
    if (!snapshot || typeof snapshot !== "object" || Array.isArray(snapshot)) {
      throw new Error("Telemetry must be an object.");
    }
    const layers = [];
    if (snapshot.moe != null) {
      const records = snapshot.moe.layers;
      if (!records || typeof records !== "object" || Array.isArray(records)) {
        throw new Error("MoE telemetry requires a layer map.");
      }
      for (const [id, record] of Object.entries(records)) {
        if (!record || !Array.isArray(record.expert_hit_counts)) {
          throw new Error("MoE layer requires observed expert hit counts.");
        }
        const tokens = count(record.token_observations, "token observations");
        const selections = count(record.expert_hit_counts.reduce(
          (sum, value) => sum + count(value, "expert hit count"), 0), "expert selections");
        const lookups = count(record.cache_lookups, "cache lookups");
        const hits = count(record.cache_hits, "cache hits");
        if (hits > lookups || (!tokens && selections)) {
          throw new Error("MoE observations are inconsistent.");
        }
        layers.push({
          id, activeExperts: tokens ? (selections / tokens).toFixed(2) : "Unavailable",
          cacheHitRate: lookups ? (100 * hits / lookups).toFixed(1) + "%" : "Unavailable",
          tokens, cacheHits: hits, cacheLookups: lookups
        });
      }
    }
    let kv = null;
    if (snapshot.paged_kv != null) {
      const used = count(snapshot.paged_kv.used_blocks, "used KV blocks");
      const total = count(snapshot.paged_kv.total_blocks, "total KV blocks");
      if (used > total || (snapshot.paged_kv.free_blocks !== undefined &&
          count(snapshot.paged_kv.free_blocks, "free KV blocks") !== total - used)) {
        throw new Error("Paged KV block observations are inconsistent.");
      }
      kv = {used, total, usage: total ? (100 * used / total).toFixed(1) + "%" : "Unavailable"};
    }
    return {layers, kv};
  }

  function render(snapshot) {
    const data = format(snapshot);
    const rows = data.layers.map(layer => "<tr><th scope=\"row\">" + escape(layer.id) +
      "</th><td>" + layer.activeExperts + "</td><td>" + layer.cacheHitRate +
      "</td><td>" + layer.tokens + "</td></tr>").join("");
    const moe = rows ? "<table><thead><tr><th>Layer</th><th>Active experts/token</th>" +
      "<th>Expert cache hit rate</th><th>Observed tokens</th></tr></thead><tbody>" +
      rows + "</tbody></table>" : "<p>MoE observations: Unavailable</p>";
    const kv = data.kv ? data.kv.used + " / " + data.kv.total + " (" + data.kv.usage + ")" :
      "Unavailable";
    return "<section class=\"phase2-telemetry\" aria-live=\"polite\"><h2>MoE &amp; Paged KV</h2>" +
      moe + "<p>Paged KV blocks: <strong>" + kv +
      "</strong></p><p>Block-table occupancy is not a physical VRAM measurement.</p></section>";
  }

  async function fetchAndRender(url, options = {}) {
    const response = await fetch(url, {signal: options.signal, cache: "no-store"});
    if (!response.ok) throw new Error("Telemetry request failed: HTTP " + response.status);
    return render(await response.json());
  }

  function mount(container, options) {
    if (!container || !options || typeof options.url !== "string" || !options.url.trim()) {
      throw new Error("Telemetry panel requires a container and a live telemetry URL.");
    }
    const intervalMs = options.intervalMs === undefined ? 1000 : options.intervalMs;
    if (!Number.isSafeInteger(intervalMs) || intervalMs < 100) {
      throw new Error("Telemetry polling interval must be at least 100 ms.");
    }
    const controller = new AbortController();
    let stopped = false;
    let timer;
    let inFlight;
    function refresh() {
      if (stopped) return Promise.reject(new Error("Telemetry panel is stopped."));
      if (inFlight) return inFlight;
      inFlight = fetchAndRender(options.url, {signal: controller.signal}).then(html => {
        if (!stopped) container.innerHTML = html;
        return html;
      }).catch(error => {
        if (!stopped) container.textContent = "Telemetry unavailable: " + error.message;
        throw error;
      }).finally(() => { inFlight = null; });
      return inFlight;
    }
    function tick() {
      refresh().catch(error => {
        if (!stopped) console.error("ATLAS live telemetry:", error);
      }).finally(() => {
        if (!stopped) timer = setTimeout(tick, intervalMs);
      });
    }
    tick();
    return {refresh, stop() {
      stopped = true;
      clearTimeout(timer);
      controller.abort();
    }};
  }

  const api = {format, render, fetchAndRender, mount};
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
    if (require.main === module) {
      if (process.argv[2] === "--json") {
        console.log(JSON.stringify({data: format(JSON.parse(process.argv[3])),
          html: render(JSON.parse(process.argv[3]))}));
      } else if (process.argv[2] === "--fetch-json") {
        fetchAndRender(process.argv[3]).then(html => console.log(JSON.stringify({html})))
          .catch(error => { console.error(error.message); process.exitCode = 1; });
      } else {
        const path = require("node:path");
        const child = require("node:child_process").spawnSync("python",
          [path.resolve(__dirname, "..", "..", "tests", "test_dashboard_phase2_telemetry.py")],
          {stdio: "inherit"});
        if (child.error) throw child.error;
        process.exitCode = child.status === null ? 1 : child.status;
      }
    }
  } else {
    root.AtlasPhase2Telemetry = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
