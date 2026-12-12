/**
 * Whisper APEX Token, Latency & Budget Resource Dashboard.
 */

export function aggregateResources(events = [], budgetLimitUsd = 10.0) {
  const list = Array.isArray(events) ? events : [];
  let totalTokens = 0;
  let totalLatencyMs = 0;
  let totalCostUsd = 0;

  for (const e of list) {
    totalTokens += Number(e.tokens || 0);
    totalLatencyMs += Number(e.latency_ms || 0);
    totalCostUsd += Number(e.cost_usd || 0);
  }

  const avgLatencyMs = list.length > 0 ? Math.round((totalLatencyMs / list.length) * 10) / 10 : 0;
  totalCostUsd = Math.round(totalCostUsd * 10000) / 10000;
  const budgetUsedPercent = budgetLimitUsd > 0 ? Math.round((totalCostUsd / budgetLimitUsd) * 1000) / 10 : 0;
  const overBudget = totalCostUsd > budgetLimitUsd;

  return {
    totalTokens,
    avgLatencyMs,
    totalCostUsd,
    budgetLimitUsd,
    budgetUsedPercent,
    overBudget,
  };
}

export function renderResourcesHTML(events = [], budgetLimitUsd = 10.0) {
  const stats = aggregateResources(events, budgetLimitUsd);
  const warn = stats.overBudget ? '<div class="budget-warning">OVER BUDGET</div>' : "";
  return `
    <section class="resources-dashboard">
      ${warn}
      <div class="res-metric">Tokens: <strong>${stats.totalTokens}</strong></div>
      <div class="res-metric">Avg Latency: <strong>${stats.avgLatencyMs} ms</strong></div>
      <div class="res-metric">Cost: <strong>$${stats.totalCostUsd} / $${stats.budgetLimitUsd} (${stats.budgetUsedPercent}%)</strong></div>
    </section>
  `.trim();
}
