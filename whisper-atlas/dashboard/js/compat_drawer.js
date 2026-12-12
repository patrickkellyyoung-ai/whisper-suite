/**
 * WhisperAI ATLAS 6-stage Compatibility Inspector drawer.
 */

export const COMPAT_STAGES = [
  "DISCOVERED",
  "FORMAT_VALIDATED",
  "METADATA_PARSED",
  "ARCH_SUPPORTED",
  "BACKEND_READY",
  "INFERENCE_VERIFIED",
];

export function buildCompatModel(report = {}) {
  const stage = String(report.stage || "DISCOVERED").toUpperCase();
  const stageIndex = Math.max(0, COMPAT_STAGES.indexOf(stage));
  const supported = Boolean(report.supported);
  const runnable = supported && (stage === "BACKEND_READY" || stage === "INFERENCE_VERIFIED");
  const reasons = Array.isArray(report.reasons)
    ? report.reasons.filter(Boolean).map(String)
    : report.reason
    ? [String(report.reason)]
    : [];

  return {
    modelId: String(report.model_id || report.id || "unknown"),
    stage,
    stageIndex,
    supported,
    runnable,
    reasons,
  };
}

export function renderCompatDrawerHTML(report = {}) {
  const model = buildCompatModel(report);
  const stepsHtml = COMPAT_STAGES.map((s, idx) => {
    const state = idx < model.stageIndex ? "passed" : idx === model.stageIndex ? "current" : "pending";
    return `<li class="compat-step ${state}" data-stage="${s}">${s}</li>`;
  }).join("\n");

  const reasonsHtml = model.reasons.length
    ? `<ul class="compat-reasons">${model.reasons.map((r) => `<li>${r}</li>`).join("")}</ul>`
    : `<p class="compat-no-reasons">No blocking issues reported.</p>`;

  const badgeText = model.runnable ? "RUNNABLE" : "NOT RUNNABLE";
  const badgeClass = model.runnable ? "badge-runnable" : "badge-blocked";

  return `
    <aside class="compat-drawer" data-model="${model.modelId}">
      <div class="compat-header">
        <h3>Compatibility Inspector: ${model.modelId}</h3>
        <span class="compat-badge ${badgeClass}">${badgeText}</span>
      </div>
      <ol class="compat-ladder">${stepsHtml}</ol>
      <div class="compat-details">${reasonsHtml}</div>
    </aside>
  `.trim();
}
