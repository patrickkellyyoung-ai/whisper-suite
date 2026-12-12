/**
 * WhisperAI ATLAS Loaded Models & Lifecycle control panel.
 */

export const VALID_BACKENDS = ["cpu-native", "torch-cuda", "native-cuda"];

async function postJson(url, body = {}) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} from ${url}`);
  }
  return res.json();
}

export async function loadModel(apiBase, modelId, backend = "native-cuda") {
  if (!VALID_BACKENDS.includes(backend)) {
    throw new Error(`Invalid backend: ${backend}`);
  }
  return postJson(`${apiBase}/v1/models/load`, { model_id: modelId, backend });
}

export async function unloadModel(apiBase, modelId) {
  return postJson(`${apiBase}/v1/models/unload`, { model_id: modelId });
}

export async function evictIdleModels(apiBase) {
  return postJson(`${apiBase}/v1/models/evict`, {});
}

export async function switchBackend(apiBase, modelId, backend) {
  if (!VALID_BACKENDS.includes(backend)) {
    throw new Error(`Invalid backend: ${backend}`);
  }
  return postJson(`${apiBase}/v1/models/switch-backend`, { model_id: modelId, backend });
}

export function computeVramGauge(gpus = []) {
  let usedMb = 0;
  let totalMb = 0;
  for (const g of gpus) {
    usedMb += Number(g.used_mb || 0);
    totalMb += Number(g.total_mb || 0);
  }
  const percent = totalMb > 0 ? Math.round((usedMb / totalMb) * 1000) / 10 : 0;
  return { usedMb, totalMb, percent };
}

export function renderLifecyclePanelHTML(models = [], gpus = []) {
  const gauge = computeVramGauge(gpus);
  const rows = models
    .map(
      (m) => `
      <div class="lifecycle-row" data-model="${String(m.id)}">
        <span>${String(m.id)} (${String(m.backend || "native-cuda")})</span>
        <button data-action="load" data-model="${String(m.id)}">Load</button>
        <button data-action="unload" data-model="${String(m.id)}">Unload</button>
      </div>`
    )
    .join("\n");

  return `
    <section class="lifecycle-panel">
      <div class="vram-gauge" data-percent="${gauge.percent}">
        VRAM: ${gauge.usedMb} / ${gauge.totalMb} MB (${gauge.percent}%)
      </div>
      <button id="evict-idle-btn">Evict Idle</button>
      <div class="lifecycle-list">${rows}</div>
    </section>
  `.trim();
}
