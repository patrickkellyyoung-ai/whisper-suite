(function (root) {
  "use strict";

  function finiteNonnegative(value, name) {
    if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
      throw new Error(name + " must be a finite non-negative number.");
    }
    return value;
  }

  function formatBytes(bytes) {
    const value = finiteNonnegative(bytes, "bytes");
    if (value < 1024) return value + " B";
    const units = ["KiB", "MiB", "GiB", "TiB"];
    let scaled = value, unit = -1;
    do { scaled /= 1024; unit += 1; } while (scaled >= 1024 && unit < units.length - 1);
    return scaled.toFixed(1) + " " + units[unit];
  }

  function normalize(snapshot) {
    if (!snapshot || typeof snapshot !== "object" || Array.isArray(snapshot)) {
      throw new Error("Telemetry snapshot must be an object.");
    }
    const ptx = snapshot.ptx_cache || {};
    const devices = Array.isArray(snapshot.gpus) ? snapshot.gpus : [];
    const slots = snapshot.slots || {};
    const used = slots.used === undefined ? null : finiteNonnegative(slots.used, "slot used");
    const total = slots.total === undefined ? null : finiteNonnegative(slots.total, "slot total");
    if (used !== null && total !== null && used > total) throw new Error("Used slots exceed total slots.");
    const gpuRows = devices.map((gpu, index) => {
      if (!gpu || typeof gpu !== "object") throw new Error("GPU telemetry records must be objects.");
      const label = String(gpu.name || gpu.device || "GPU " + index);
      const bandwidth = gpu.bandwidth_gb_s === undefined ? null : finiteNonnegative(gpu.bandwidth_gb_s, "GPU bandwidth");
      const memoryUsed = gpu.memory_used_bytes === undefined ? null : finiteNonnegative(gpu.memory_used_bytes, "GPU memory used");
      const memoryTotal = gpu.memory_total_bytes === undefined ? null : finiteNonnegative(gpu.memory_total_bytes, "GPU memory total");
      if (memoryUsed !== null && memoryTotal !== null && memoryUsed > memoryTotal) throw new Error("GPU memory used exceeds total.");
      return {label, backend: gpu.backend || "", bandwidth, memoryUsed, memoryTotal,
        utilization: gpu.utilization_percent === undefined ? null : finiteNonnegative(gpu.utilization_percent, "GPU utilization")};
    });
    return {
      ptx: {files: ptx.files === undefined ? null : finiteNonnegative(ptx.files, "PTX file count"),
        bytes: ptx.bytes === undefined ? null : finiteNonnegative(ptx.bytes, "PTX cache bytes"),
        hits: ptx.hits === undefined ? null : finiteNonnegative(ptx.hits, "PTX cache hits"),
        misses: ptx.misses === undefined ? null : finiteNonnegative(ptx.misses, "PTX cache misses"),
        path: typeof ptx.path === "string" ? ptx.path : null},
      gpus: gpuRows,
      slots: {used, total, activeRequests: slots.active_requests === undefined ? null : finiteNonnegative(slots.active_requests, "active requests")},
      sampledAt: typeof snapshot.sampled_at === "string" ? snapshot.sampled_at : "Unavailable"
    };
  }

  function metric(value, formatter) { return value === null ? "Unavailable" : formatter(value); }
  function render(snapshot) {
    const data = normalize(snapshot);
    const ptx = "<dl><dt>Cache files</dt><dd>" + metric(data.ptx.files, String) +
      "</dd><dt>Cache size</dt><dd>" + metric(data.ptx.bytes, formatBytes) +
      "</dd><dt>Hits / misses</dt><dd>" + (data.ptx.hits === null || data.ptx.misses === null ? "Unavailable" : data.ptx.hits + " / " + data.ptx.misses) +
      "</dd><dt>Cache path</dt><dd>" + (data.ptx.path || "Unavailable") + "</dd></dl>";
    const gpu = data.gpus.length ? "<table><thead><tr><th>Adapter</th><th>Measured bandwidth</th><th>Memory used</th><th>Utilization</th></tr></thead><tbody>" +
      data.gpus.map(item => "<tr><th>" + item.label + (item.backend ? " (" + item.backend + ")" : "") + "</th><td>" + metric(item.bandwidth, v => v.toFixed(2) + " GB/s") +
        "</td><td>" + (item.memoryUsed === null ? "Unavailable" : formatBytes(item.memoryUsed) + (item.memoryTotal === null ? "" : " / " + formatBytes(item.memoryTotal))) +
        "</td><td>" + metric(item.utilization, v => v.toFixed(1) + "%") + "</td></tr>").join("") + "</tbody></table>" : "<p>Per-GPU telemetry: Unavailable</p>";
    const slot = data.slots.used === null || data.slots.total === null ? "Unavailable" : data.slots.used + " / " + data.slots.total;
    return "<section class=\"silicon-telemetry\" aria-live=\"polite\"><h2>Pure-Silicon Runtime Telemetry</h2><h3>PTX cache</h3>" + ptx +
      "<h3>Per-GPU bandwidth and memory</h3>" + gpu + "<h3>Inference slots</h3><p>Used / total: <strong>" + slot +
      "</strong>; active requests: " + metric(data.slots.activeRequests, String) + "</p><p>Sampled: " + data.sampledAt +
      "</p><p>Bandwidth is shown only when supplied as a measured live value.</p></section>";
  }

  async function fetchSnapshot(url, fetchImpl) {
    const fetcher = fetchImpl || root.fetch;
    const response = await fetcher(url, {cache: "no-store"});
    if (!response.ok) throw new Error("Telemetry request failed: HTTP " + response.status);
    return response.json();
  }

  function mount(container, options) {
    if (!container || !options || typeof options.url !== "string" || !options.url.trim()) throw new Error("Telemetry panel needs a container and endpoint URL.");
    const interval = options.intervalMs === undefined ? 5000 : options.intervalMs;
    if (!Number.isSafeInteger(interval) || interval < 250) throw new Error("Polling interval must be at least 250 ms.");
    let stopped = false, timer = null, inFlight = null;
    async function refresh() {
      if (stopped) throw new Error("Telemetry panel has stopped.");
      if (inFlight) return inFlight;
      inFlight = fetchSnapshot(options.url, options.fetch).then(render).then(html => {if (!stopped) container.innerHTML = html; return html;})
        .catch(error => {if (!stopped) container.textContent = "Telemetry unavailable: " + error.message; throw error;})
        .finally(() => {inFlight = null;});
      return inFlight;
    }
    function tick() { refresh().catch(() => {}).finally(() => {if (!stopped) timer = setTimeout(tick, interval);}); }
    tick();
    return {refresh, stop() {stopped = true; if (timer !== null) clearTimeout(timer);}};
  }

  const api = {formatBytes, normalize, render, fetchSnapshot, mount};
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
    if (require.main === module) {
      if (process.argv[2] === "--json") console.log(JSON.stringify({data: normalize(JSON.parse(process.argv[3])), html: render(JSON.parse(process.argv[3]))}));
      else { const child=require("node:child_process").spawnSync("python",[require("node:path").resolve(__dirname,"..","tests","test_silicon_122_telemetry.py")],{stdio:"inherit"}); if(child.error)throw child.error;process.exitCode=child.status===null?1:child.status; }
    }
  } else root.AtlasSiliconTelemetry = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
