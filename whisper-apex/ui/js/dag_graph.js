/**
 * Whisper APEX Task Dependency DAG Graph Visualizer (APEX-137).
 *
 * Tasks declare `dependsOn: [taskId, ...]`. This module turns that list into a
 * deterministic layered DAG: a topological layering (so an arrow always runs
 * from an earlier layer to a later one), cycle detection that names the exact
 * loop, and an SVG rendering with orthogonal edges and status colours.
 *
 * DOM-free: everything returns plain data or an SVG string, so it runs in the
 * browser, in a worker, or under Node for tests.
 */

const NODE_W = 168;
const NODE_H = 44;
const GAP_X = 56;
const GAP_Y = 18;
const PAD = 24;

function asId(value) {
  return value === null || value === undefined ? "" : String(value);
}

function depsOf(task) {
  const raw = task.dependsOn ?? task.depends_on ?? task.deps ?? [];
  if (!Array.isArray(raw)) return [];
  const seen = new Set();
  const out = [];
  for (const dep of raw) {
    const id = asId(dep);
    if (!id || seen.has(id) || id === asId(task.id)) continue;
    seen.add(id);
    out.push(id);
  }
  return out;
}

/**
 * Build a normalised graph.
 *
 * Unknown dependencies are reported in `missing` instead of inventing nodes, so
 * a typo in a task list is visible rather than silently absorbed.
 */
export function buildGraph(tasks = []) {
  const list = Array.isArray(tasks) ? tasks : [];
  const nodes = new Map();
  const missing = [];

  for (const task of list) {
    const id = asId(task?.id);
    if (!id) continue;
    nodes.set(id, {
      id,
      label: String(task.title ?? task.label ?? id),
      status: String(task.status ?? "pending").toLowerCase(),
      dependsOn: depsOf(task),
    });
  }

  const edges = [];
  for (const node of nodes.values()) {
    for (const dep of node.dependsOn) {
      if (!nodes.has(dep)) {
        missing.push({ from: dep, to: node.id });
        continue;
      }
      edges.push({ from: dep, to: node.id, key: `${dep}->${node.id}` });
    }
  }

  edges.sort((a, b) => (a.from + a.to).localeCompare(b.from + b.to));
  return {
    nodes: [...nodes.values()].sort((a, b) => a.id.localeCompare(b.id)),
    edges,
    missing,
  };
}

/**
 * Kahn layering with cycle detection.
 *
 * Returns `{ ok, layers, cycle }`. A node sits one layer after its deepest
 * dependency, so every edge points strictly forward. When the graph cannot be
 * fully ordered the leftover nodes form one or more cycles and `cycle` names a
 * concrete loop (a -> b -> c -> a) an operator can act on.
 */
export function topoLayers(graph) {
  const nodes = graph?.nodes ?? [];
  const byId = new Map(nodes.map((n) => [n.id, n]));
  const indegree = new Map(nodes.map((n) => [n.id, 0]));
  const out = new Map(nodes.map((n) => [n.id, []]));

  for (const edge of graph?.edges ?? []) {
    if (!byId.has(edge.from) || !byId.has(edge.to)) continue;
    out.get(edge.from).push(edge.to);
    indegree.set(edge.to, indegree.get(edge.to) + 1);
  }

  const layers = [];
  let frontier = nodes
    .filter((n) => indegree.get(n.id) === 0)
    .map((n) => n.id)
    .sort();

  const placed = new Set();
  while (frontier.length > 0) {
    layers.push(frontier);
    const next = [];
    for (const id of frontier) {
      placed.add(id);
      for (const target of out.get(id)) {
        indegree.set(target, indegree.get(target) - 1);
        if (indegree.get(target) === 0) next.push(target);
      }
    }
    frontier = [...new Set(next)].sort();
  }

  if (placed.size === nodes.length) {
    return { ok: true, layers, cycle: [] };
  }

  const stuck = nodes.filter((n) => !placed.has(n.id)).map((n) => n.id).sort();
  return { ok: false, layers, cycle: findCycle(graph, stuck) };
}

/** Depth-first search that returns one concrete cycle path, e.g. ["a","b","a"]. */
export function findCycle(graph, candidates = null) {
  const allowed = candidates ? new Set(candidates) : null;
  const adjacency = new Map();
  for (const node of graph?.nodes ?? []) {
    adjacency.set(node.id, []);
  }
  for (const edge of graph?.edges ?? []) {
    if (adjacency.has(edge.from) && adjacency.has(edge.to)) {
      adjacency.get(edge.from).push(edge.to);
    }
  }
  for (const list of adjacency.values()) list.sort();

  const state = new Map(); // 0 unvisited, 1 on stack, 2 done
  const stack = [];

  const visit = (id) => {
    state.set(id, 1);
    stack.push(id);
    for (const next of adjacency.get(id) ?? []) {
      if (allowed && !allowed.has(next)) continue;
      const seen = state.get(next) ?? 0;
      if (seen === 1) {
        const start = stack.indexOf(next);
        return [...stack.slice(start), next];
      }
      if (seen === 0) {
        const found = visit(next);
        if (found) return found;
      }
    }
    stack.pop();
    state.set(id, 2);
    return null;
  };

  for (const id of [...adjacency.keys()].sort()) {
    if (allowed && !allowed.has(id)) continue;
    if ((state.get(id) ?? 0) === 0) {
      const found = visit(id);
      if (found) return found;
    }
  }
  return [];
}

/**
 * Assign x/y positions layer by layer, with each column centred vertically.
 * Positions are stable for the same input, which keeps the view from jumping
 * between refreshes.
 */
export function layoutGraph(graph, options = {}) {
  const nodeWidth = options.nodeWidth ?? NODE_W;
  const nodeHeight = options.nodeHeight ?? NODE_H;
  const gapX = options.gapX ?? GAP_X;
  const gapY = options.gapY ?? GAP_Y;
  const pad = options.pad ?? PAD;

  const { layers } = topoLayers(graph);
  const positions = new Map();
  let widest = 0;
  layers.forEach((layer) => {
    widest = Math.max(widest, layer.length);
  });

  // Nodes trapped in a cycle have no topological layer. They still belong on
  // screen (that is the whole point of flagging them), so they get a final
  // "unresolved" column rather than vanishing from the view.
  const placed = new Set(layers.flat());
  const leftover = (graph?.nodes ?? [])
    .map((node) => node.id)
    .filter((id) => !placed.has(id))
    .sort();
  const ordered = leftover.length > 0 ? [...layers, leftover] : [...layers];
  widest = Math.max(widest, leftover.length);

  const height = Math.max(nodeHeight, widest * nodeHeight + Math.max(0, widest - 1) * gapY);

  ordered.forEach((layer, column) => {
    const stackHeight = layer.length * nodeHeight + Math.max(0, layer.length - 1) * gapY;
    const top = pad + (height - stackHeight) / 2;
    layer.forEach((id, row) => {
      positions.set(id, {
        x: pad + column * (nodeWidth + gapX),
        y: top + row * (nodeHeight + gapY),
      });
    });
  });

  const width = pad * 2 + Math.max(1, ordered.length) * nodeWidth
    + Math.max(0, ordered.length - 1) * gapX;

  return {
    positions,
    width,
    height: height + pad * 2,
    nodeWidth,
    nodeHeight,
    columns: ordered.length,
  };
}

function escapeXml(text) {
  return String(text ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function clip(text, max) {
  const value = String(text ?? "");
  return value.length <= max ? value : `${value.slice(0, max - 1)}…`;
}

/**
 * Render the graph as a standalone inline SVG string.
 *
 * Edges leave a node's right edge and enter the next node's left edge as a
 * cubic curve with an arrowhead marker; nodes are coloured by status. The
 * cycle warning is rendered into the markup so a broken graph is never drawn
 * as if it were safe.
 */
export function renderDAGSVG(graph, options = {}) {
  const layout = options.layout ?? layoutGraph(graph, options);
  const nodeWidth = layout.nodeWidth;
  const nodeHeight = layout.nodeHeight;
  const { ok, cycle } = options.layers ?? topoLayers(graph);
  const cycleSet = new Set(cycle);
  const parts = [];

  parts.push(
    `<svg class="dag-graph" xmlns="http://www.w3.org/2000/svg" width="${layout.width}" ` +
      `height="${layout.height}" viewBox="0 0 ${layout.width} ${layout.height}" ` +
      `role="img" aria-label="Task dependency graph">`
  );
  parts.push(
    `<defs><marker id="dag-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" ` +
      `markerHeight="7" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" ` +
      `fill="#64748b"/></marker></defs>`
  );

  for (const edge of graph?.edges ?? []) {
    const from = layout.positions.get(edge.from);
    const to = layout.positions.get(edge.to);
    if (!from || !to) continue;
    const x1 = from.x + nodeWidth;
    const y1 = from.y + nodeHeight / 2;
    const x2 = to.x;
    const y2 = to.y + nodeHeight / 2;
    const bend = Math.max(24, (x2 - x1) / 2);
    const inCycle = cycleSet.has(edge.from) && cycleSet.has(edge.to);
    parts.push(
      `<path class="dag-edge${inCycle ? " dag-edge-cycle" : ""}" d="M ${x1} ${y1} ` +
        `C ${x1 + bend} ${y1}, ${x2 - bend} ${y2}, ${x2} ${y2}" fill="none" ` +
        `stroke="${inCycle ? "#dc2626" : "#64748b"}" stroke-width="1.5" ` +
        `marker-end="url(#dag-arrow)" data-from="${escapeXml(edge.from)}" ` +
        `data-to="${escapeXml(edge.to)}"/>`
    );
  }

  for (const node of graph?.nodes ?? []) {
    const pos = layout.positions.get(node.id);
    if (!pos) continue;
    const inCycle = cycleSet.has(node.id);
    parts.push(
      `<g class="dag-node status-${escapeXml(node.status)}${inCycle ? " dag-node-cycle" : ""}" ` +
        `data-id="${escapeXml(node.id)}" transform="translate(${pos.x} ${pos.y})">` +
        `<title>${escapeXml(node.id)} — ${escapeXml(node.label)} (${escapeXml(node.status)})</title>` +
        `<rect width="${nodeWidth}" height="${nodeHeight}" rx="8" ` +
        `fill="${inCycle ? "#fee2e2" : "#0f172a"}" ` +
        `stroke="${inCycle ? "#dc2626" : "#334155"}" stroke-width="1.5"/>` +
        `<text x="10" y="18" fill="#e2e8f0" font-size="11" font-family="ui-monospace,monospace">` +
        `${escapeXml(clip(node.id, 22))}</text>` +
        `<text x="10" y="33" fill="#94a3b8" font-size="11" font-family="system-ui,sans-serif">` +
        `${escapeXml(clip(node.label, 24))}</text>` +
        `</g>`
    );
  }

  if (!ok) {
    parts.push(
      `<g class="dag-cycle-warning"><rect x="0" y="0" width="${layout.width}" height="20" ` +
        `fill="#7f1d1d"/><text x="8" y="14" fill="#fecaca" font-size="11" ` +
        `font-family="system-ui,sans-serif">dependency cycle: ` +
        `${escapeXml(cycle.join(" → "))}</text></g>`
    );
  }

  parts.push("</svg>");
  return parts.join("");
}

/**
 * Small stateful view: keeps the last graph result and re-renders on update.
 * `container` is optional so the view is testable without a DOM.
 */
export function createDAGView(container = null, options = {}) {
  const view = {
    container,
    options,
    graph: { nodes: [], edges: [], missing: [] },
    layers: { ok: true, layers: [], cycle: [] },
    get svg() {
      return renderDAGSVG(view.graph, { layers: view.layers, ...view.options });
    },
    get summary() {
      return {
        nodes: view.graph.nodes.length,
        edges: view.graph.edges.length,
        missing: view.graph.missing.length,
        columns: view.layers.layers.length,
        acyclic: view.layers.ok,
        cycle: view.layers.cycle,
      };
    },
    update(tasks) {
      view.graph = buildGraph(tasks);
      view.layers = topoLayers(view.graph);
      view.render();
      return view;
    },
    render() {
      if (view.container && typeof view.container === "object" && "innerHTML" in view.container) {
        view.container.innerHTML = view.svg;
      }
      return view;
    },
  };
  view.graph = buildGraph(options.tasks ?? []);
  view.layers = topoLayers(view.graph);
  return view;
}

export default {
  buildGraph,
  topoLayers,
  findCycle,
  layoutGraph,
  renderDAGSVG,
  createDAGView,
};
