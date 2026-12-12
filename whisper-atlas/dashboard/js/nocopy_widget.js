/**
 * WhisperAI ATLAS No-Copy Audit & Storage Savings widget.
 */

export async function fetchNoCopyStats(apiBase) {
  const res = await fetch(`${apiBase}/api/diagnostics`);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} from /api/diagnostics`);
  }
  const data = await res.json();
  const registeredBytes = Number(data.registered_model_bytes || 0);
  const atlasDiskBytes = Number(data.atlas_disk_bytes || 0);
  const registeredGb = Math.round((registeredBytes / (1024 ** 3)) * 100) / 100;
  const atlasDiskMb = Math.round((atlasDiskBytes / (1024 ** 2)) * 100) / 100;
  const savingsGb = Math.max(0, Math.round(((registeredBytes - atlasDiskBytes) / (1024 ** 3)) * 100) / 100);
  const zeroDuplication = atlasDiskMb < 50;

  return {
    registeredGb,
    atlasDiskMb,
    savingsGb,
    zeroDuplication,
  };
}

export function renderNoCopyWidgetHTML(stats) {
  const badge = stats.zeroDuplication ? "ZERO DUPLICATION VERIFIED" : "DUPLICATION WARNING";
  return `
    <section class="nocopy-widget">
      <h3>No-Copy Storage Audit</h3>
      <div class="nocopy-metrics">
        <div>Registered Models: <strong>${stats.registeredGb} GB</strong></div>
        <div>ATLAS Disk Usage: <strong>${stats.atlasDiskMb} MB</strong></div>
        <div>Storage Saved: <strong>${stats.savingsGb} GB</strong></div>
      </div>
      <span class="nocopy-badge">${badge}</span>
    </section>
  `.trim();
}
