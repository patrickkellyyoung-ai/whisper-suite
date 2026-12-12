/**
 * Whisper APEX Live Task Queue & Progress Panel.
 */

export function computeProgress(tasks = []) {
  const list = Array.isArray(tasks) ? tasks : [];
  const total = list.length;
  let completed = 0;
  let inProgress = 0;
  let pending = 0;
  let failed = 0;

  for (const t of list) {
    const s = String(t.status || "pending").toLowerCase();
    if (s === "completed" || s === "done") completed += 1;
    else if (s === "in_progress" || s === "running") inProgress += 1;
    else if (s === "failed" || s === "error") failed += 1;
    else pending += 1;
  }

  const percent = total > 0 ? Math.round((completed / total) * 100) : 0;
  return { total, completed, inProgress, pending, failed, percent };
}

export function renderTaskQueueHTML(tasks = []) {
  const prog = computeProgress(tasks);
  const rows = (Array.isArray(tasks) ? tasks : [])
    .map(
      (t) => `
      <li class="task-item status-${String(t.status || "pending")}" data-id="${String(t.id || "")}">
        <span class="task-title">${String(t.title || t.id || "Untitled")}</span>
        <span class="task-status">${String(t.status || "pending")}</span>
      </li>`
    )
    .join("\n");

  return `
    <section class="task-queue-panel">
      <div class="progress-header">
        <span>Progress: ${prog.completed}/${prog.total} (${prog.percent}%)</span>
        <progress value="${prog.completed}" max="${Math.max(1, prog.total)}"></progress>
      </div>
      <ul class="task-list">${rows}</ul>
    </section>
  `.trim();
}

export async function fetchAndRenderTasks(apiBase, container) {
  const res = await fetch(`${apiBase}/api/tasks`);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status} from /api/tasks`);
  }
  const tasks = await res.json();
  if (container) {
    container.innerHTML = renderTaskQueueHTML(tasks);
  }
  return tasks;
}
