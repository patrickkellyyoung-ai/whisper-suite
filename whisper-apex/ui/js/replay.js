/**
 * Whisper APEX Recorded Execution Replay Viewer.
 */

export function createReplayState(frames = []) {
  const list = Array.isArray(frames) ? frames : [];
  return {
    frames: list,
    cursor: 0,
    total: list.length,
  };
}

export function stepReplay(state, delta = 1) {
  if (!state || state.total === 0) {
    return { frames: [], cursor: 0, total: 0 };
  }
  const next = Math.max(0, Math.min(state.total - 1, state.cursor + delta));
  return { ...state, cursor: next };
}

export function renderReplayViewerHTML(state) {
  if (!state || state.total === 0) {
    return '<section class="replay-viewer"><p>No recorded frames.</p></section>';
  }
  const frame = state.frames[state.cursor] || {};
  return `
    <section class="replay-viewer" data-cursor="${state.cursor}">
      <div class="replay-scrubber">Frame ${state.cursor + 1} / ${state.total}</div>
      <div class="replay-step">${String(frame.step_id || "step")} — ${String(frame.action || "")}</div>
      <pre class="replay-output">${String(frame.output || "")}</pre>
    </section>
  `.trim();
}
