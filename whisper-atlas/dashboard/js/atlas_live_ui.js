(function () {
  "use strict";
  const history = [];
  let inFlight = false;
  const byId = id => document.getElementById(id);
  const finite = value => typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : 0;
  const bytes = value => {
    let n = finite(value), unit = "B";
    for (const next of ["KiB", "MiB", "GiB", "TiB"]) {
      if (n < 1024) break;
      n /= 1024; unit = next;
    }
    return `${n.toFixed(unit === "B" ? 0 : 1)} ${unit}`;
  };
  const element = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = String(text);
    return node;
  };
  function renderGpus(gpus) {
    const root = byId("gpu-list");
    root.replaceChildren();
    byId("gpu-count").textContent = `${gpus.length} detected`;
    if (!gpus.length) {
      root.append(element("p", "muted", "No GPU reported. ATLAS is using its available CPU backend."));
      return;
    }
    for (const gpu of gpus) {
      const used = finite(gpu.used_vram_mb) * 1048576;
      const total = finite(gpu.total_vram_mb) * 1048576;
      const pct = total ? Math.min(100, used / total * 100) : 0;
      const card = element("article", "gpu");
      const title = element("div", "gpu-title");
      title.append(element("span", "", gpu.name || gpu.device || "GPU"));
      title.append(element("span", "muted", gpu.device || ""));
      const meta = element("p", "gpu-meta", `${finite(gpu.used_vram_mb).toFixed(1)} / ${finite(gpu.total_vram_mb).toFixed(1)} MiB used · ATLAS ${finite(gpu.atlas_allocated_mb).toFixed(1)} MiB · ${gpu.bf16_supported ? "BF16" : "FP16"}`);
      const bar = element("div", "bar");
      const fill = element("span");
      fill.style.width = `${pct}%`;
      bar.append(fill); card.append(title, meta, bar); root.append(card);
    }
  }
  function renderKv(kv) {
    byId("kv-state").textContent = kv.status.replaceAll("_", " ");
    byId("kv-detail").textContent = `${bytes(kv.allocated_bytes)} live · ${finite(kv.sequence_tokens)} tokens · ${finite(kv.active_requests)} active`;
    const root = byId("kv-models"); root.replaceChildren();
    if (!kv.models.length) {
      root.append(element("p", "muted", "No model loaded; KV allocation is 0 B.")); return;
    }
    for (const model of kv.models) {
      const row = element("div", "kv-row");
      row.append(element("strong", "", model.model || "Model"));
      const detail = model.status === "not_instrumented"
        ? "Cache telemetry is not exposed by this backend."
        : `${model.status}: ${bytes(model.allocated_bytes)} · ${finite(model.sequence_tokens)} tokens · context limit ${finite(model.context_limit) || "unknown"}`;
      row.append(element("span", "", detail)); root.append(row);
    }
  }
  function drawChart() {
    const canvas = byId("rate-chart"), ctx = canvas.getContext("2d");
    const ratio = window.devicePixelRatio || 1;
    const width = Math.max(300, canvas.clientWidth), height = 180;
    canvas.width = width * ratio; canvas.height = height * ratio;
    ctx.scale(ratio, ratio); ctx.clearRect(0, 0, width, height);
    ctx.strokeStyle = "#273243"; ctx.lineWidth = 1;
    for (let i = 1; i <= 3; i++) { const y = height * i / 4; ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(width, y); ctx.stroke(); }
    if (history.length < 2) return;
    const max = Math.max(1, ...history.map(finite));
    ctx.strokeStyle = "#5eead4"; ctx.lineWidth = 2; ctx.beginPath();
    history.forEach((value, index) => {
      const x = index * width / (history.length - 1), y = height - 8 - finite(value) / max * (height - 16);
      if (index === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }); ctx.stroke();
  }
  async function refresh() {
    if (inFlight) return;
    inFlight = true;
    try {
      const response = await fetch("/ui/telemetry", {cache: "no-store"});
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      byId("connection").textContent = "Live"; byId("pulse").classList.add("online");
      byId("tok-s").textContent = `${finite(data.tok_s).toFixed(1)} tok/s`;
      byId("requests").textContent = String(finite(data.active_requests));
      byId("request-total").textContent = `${finite(data.total_requests)} total · ${finite(data.generated_tokens)} generated tokens`;
      byId("backend").textContent = data.selected_backend || "unknown";
      byId("uptime").textContent = `Uptime ${finite(data.uptime_s).toFixed(0)} s · ${finite(data.cpu_count)} CPU threads`;
      renderKv(data.kv_cache || {status: "unavailable", allocated_bytes: 0, sequence_tokens: 0, active_requests: 0, models: []});
      renderGpus(Array.isArray(data.gpus) ? data.gpus : []);
      byId("sample-time").textContent = data.sampled_at || "unknown sample time";
      history.push(finite(data.tok_s)); if (history.length > 60) history.shift(); drawChart();
    } catch (error) {
      byId("connection").textContent = `Telemetry unavailable: ${error.message}`;
      byId("pulse").classList.remove("online");
    } finally { inFlight = false; }
  }
  window.addEventListener("resize", drawChart);
  refresh(); window.setInterval(refresh, 1000);
}());
