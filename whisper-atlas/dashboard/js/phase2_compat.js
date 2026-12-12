/**
 * WhisperAI ATLAS Phase 2 Model Library: honest compatibility & arch badges.
 */

export function buildPhase2Badges(model = {}) {
  const arch = String(model.arch || "unknown");
  const quants = Array.isArray(model.quant_types)
    ? model.quant_types.map(String)
    : Array.isArray(model.quants)
    ? model.quants.map(String)
    : model.quant_type
    ? [String(model.quant_type)]
    : ["F16"];
  const expertCount = Number(model.num_experts ?? model.expertCount ?? 0);
  const supported = Boolean(model.supported);
  const compatLabel = supported ? "COMPATIBLE" : "UNSUPPORTED";

  return {
    id: String(model.id || "unknown"),
    arch,
    quants,
    expertCount,
    supported,
    compatLabel,
  };
}

export function renderPhase2ModelBadgesHTML(model = {}) {
  const info = buildPhase2Badges(model);
  const quantBadges = info.quants.map((q) => `<span class="badge quant-badge">${q}</span>`).join(" ");
  const moeBadge = info.expertCount > 0 ? `<span class="badge moe-badge">${info.expertCount}E MoE</span>` : "";
  const compatClass = info.supported ? "badge-ok" : "badge-err";

  return `
    <div class="phase2-model-badges" data-model="${info.id}">
      <span class="badge arch-badge">${info.arch}</span>
      ${quantBadges}
      ${moeBadge}
      <span class="badge compat-badge ${compatClass}">${info.compatLabel}</span>
    </div>
  `.trim();
}
