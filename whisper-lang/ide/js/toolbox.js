// Whisper Visual Designer Component Toolbox
// Searchable palette for dragging std.ui widgets onto the visual canvas.

export const TOOLBOX_ITEMS = [
  { id: "button", label: "Button", category: "Controls", widget: "std.ui.Button", defaultProps: { text: "Click Me" } },
  { id: "input", label: "Input", category: "Controls", widget: "std.ui.Input", defaultProps: { placeholder: "Enter text..." } },
  { id: "table", label: "Table", category: "Data", widget: "std.ui.Table", defaultProps: { columns: ["Name", "Value"], rows: [] } },
  { id: "chart", label: "Chart", category: "Data", widget: "std.ui.Chart", defaultProps: { kind: "line", series: [] } },
  { id: "ai_chat", label: "AI Chat", category: "AI", widget: "std.ui.AIChat", defaultProps: { model: "whisper-default", stream: true } },
];

export function filterToolbox(query = "", category = "All") {
  const q = String(query).trim().toLowerCase();
  return TOOLBOX_ITEMS.filter((item) => {
    const catMatch = category === "All" || item.category === category;
    const textMatch = !q || item.label.toLowerCase().includes(q) || item.widget.toLowerCase().includes(q);
    return catMatch && textMatch;
  });
}

export function renderToolbox(container, { query = "", category = "All", onDragStart } = {}) {
  if (!container) return [];
  const items = filterToolbox(query, category);
  container.innerHTML = "";
  for (const item of items) {
    const el = document.createElement("div");
    el.className = "toolbox-item";
    el.draggable = true;
    el.dataset.widgetId = item.id;
    el.textContent = `${item.label} (${item.category})`;
    el.addEventListener("dragstart", (ev) => {
      if (ev.dataTransfer) {
        ev.dataTransfer.setData("application/whisper-widget", JSON.stringify(item));
      }
      if (typeof onDragStart === "function") onDragStart(item);
    });
    container.appendChild(el);
  }
  return items;
}
