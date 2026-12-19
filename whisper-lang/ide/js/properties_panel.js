// Whisper Visual Designer Live Properties Inspector
// Right-hand Visual Studio-style Properties grid updating selected canvas components live.

export const PROPERTY_GROUPS = [
  { group: "Content", keys: ["text", "placeholder"] },
  { group: "Appearance", keys: ["color", "backgroundColor"] },
  { group: "Layout", keys: ["width", "height", "padding", "margin"] },
  { group: "Bindings", keys: ["onClick", "modelBinding"] },
];

export function renderPropertiesPanel(container, component, onChange) {
  if (!container) return;
  container.innerHTML = "";
  if (!component) {
    container.textContent = "No component selected";
    return;
  }
  const props = component.props || {};
  for (const grp of PROPERTY_GROUPS) {
    const section = document.createElement("div");
    section.className = "prop-group";
    const title = document.createElement("h4");
    title.textContent = grp.group;
    section.appendChild(title);

    for (const key of grp.keys) {
      if (!(key in props) && grp.group !== "Bindings") continue;
      const row = document.createElement("label");
      row.className = "prop-row";
      row.textContent = key;
      const input = document.createElement("input");
      input.value = props[key] ?? "";
      input.addEventListener("input", (e) => {
        props[key] = e.target.value;
        if (typeof onChange === "function") onChange(component, key, props[key]);
      });
      row.appendChild(input);
      section.appendChild(row);
    }
    container.appendChild(section);
  }
}
