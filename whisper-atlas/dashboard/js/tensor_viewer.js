/**
 * ATLAS-256: Metadata & Tensor Table viewer.
 *
 * Inspects every tensor's name, shape, dtype, byte size, and shard from
 * metadata only -- model weights are never loaded. Renders an HTML table
 * that works for GGUF and Safetensors tensors alike.
 *
 * Usage:
 *   import { TensorTableViewer, formatBytes } from "./tensor_viewer.js";
 *   const viewer = new TensorTableViewer(container);
 *   viewer.render(tensors);   // tensors: [{name, shape, dtype, byte_size, shard}]
 */

export function formatBytes(bytes) {
  const n = Number(bytes) || 0;
  if (n < 1024) return `${n} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let val = n / 1024;
  let idx = 0;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx += 1;
  }
  return `${val.toFixed(1)} ${units[idx]}`;
}

export function formatShape(shape) {
  if (!Array.isArray(shape) || shape.length === 0) return "scalar";
  return shape.map(String).join(" x ");
}

export function normalizeDtype(dtype) {
  const d = String(dtype || "unknown").toLowerCase();
  const aliases = {
    f32: "F32",
    float32: "F32",
    f16: "F16",
    float16: "F16",
    bf16: "BF16",
    q4_0: "Q4_0",
    q8_0: "Q8_0",
    i8: "I8",
  };
  return aliases[d] || d.toUpperCase();
}

export class TensorTableViewer {
  constructor(container) {
    if (!container) {
      throw new Error("TensorTableViewer requires a container element");
    }
    this.container = container;
    this.tensors = [];
    this.formatFilter = "all";
    this.dtypeFilter = "all";
    this.shardFilter = "all";
  }

  setTensors(tensors) {
    this.tensors = Array.isArray(tensors) ? tensors : [];
    return this.tensors;
  }

  setFilters({ format = "all", dtype = "all", shard = "all" } = {}) {
    this.formatFilter = String(format).toLowerCase();
    this.dtypeFilter = String(dtype).toLowerCase();
    this.shardFilter = String(shard).toLowerCase();
  }

  filteredTensors() {
    return this.tensors.filter((t) => {
      const fmt = String(t.format || "unknown").toLowerCase();
      if (this.formatFilter !== "all" && fmt !== this.formatFilter) return false;
      const dtype = String(t.dtype || "unknown").toLowerCase();
      if (this.dtypeFilter !== "all" && dtype !== this.dtypeFilter) return false;
      const shard = String(t.shard || "unknown").toLowerCase();
      if (this.shardFilter !== "all" && shard !== this.shardFilter) return false;
      return true;
    });
  }

  render(tensors) {
    if (tensors !== undefined) {
      this.setTensors(tensors);
    }
    const rows = this.filteredTensors();
    const header = `
      <thead>
        <tr>
          <th>Name</th>
          <th>Shape</th>
          <th>DType</th>
          <th>Byte Size</th>
          <th>Shard</th>
          <th>Format</th>
        </tr>
      </thead>
    `;
    const body = rows
      .map(
        (t) => `
        <tr data-name="${escapeHtml(String(t.name || ""))}">
          <td>${escapeHtml(String(t.name || ""))}</td>
          <td>${formatShape(t.shape)}</td>
          <td>${normalizeDtype(t.dtype)}</td>
          <td>${formatBytes(t.byte_size)}</td>
          <td>${escapeHtml(String(t.shard || "0"))}</td>
          <td>${escapeHtml(String(t.format || "unknown"))}</td>
        </tr>
      `
      )
      .join("");
    const empty =
      rows.length === 0
        ? `<tbody><tr><td colspan="5">No tensors match the current filters.</td></tr></tbody>`
        : `<tbody>${body}</tbody>`;
    this.container.innerHTML = `<table class="tensor-table">${header}${empty}</table>`;
    return rows.length;
  }

  clear() {
    this.tensors = [];
    this.container.innerHTML = "";
  }
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}
