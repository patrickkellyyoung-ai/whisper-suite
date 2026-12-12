/**
 * WhisperAI ATLAS Error Toast & Honest Offline Banner.
 */

export function formatOfflineBanner(reason = "ATLAS backend unreachable") {
  return {
    visible: true,
    level: "error",
    message: `OFFLINE: ${String(reason)}`,
  };
}

export function createErrorToast(error, context = "Runtime") {
  const detail = error instanceof Error ? error.message : String(error || "Unknown error");
  return {
    id: `toast-${Date.now()}`,
    level: "error",
    title: `${String(context)} Error`,
    detail,
  };
}

export async function checkBackendHealth(apiBase) {
  try {
    const res = await fetch(`${apiBase}/health`);
    if (!res.ok) {
      return {
        online: false,
        banner: formatOfflineBanner(`Backend returned HTTP ${res.status}`),
      };
    }
    return { online: true, banner: { visible: false, level: "ok", message: "" } };
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    return {
      online: false,
      banner: formatOfflineBanner(msg),
    };
  }
}

export function renderTopbarHTML({ online = false, banner = null, toasts = [] } = {}) {
  const bannerHtml =
    !online && banner && banner.visible
      ? `<div class="offline-banner" role="alert">${banner.message}</div>`
      : "";
  const toastsHtml = toasts
    .map((t) => `<div class="error-toast" role="alert"><strong>${t.title}:</strong> ${t.detail}</div>`)
    .join("\n");
  return `
    <div class="topbar-alerts">
      ${bannerHtml}
      <div class="toast-stack">${toastsHtml}</div>
    </div>
  `.trim();
}
