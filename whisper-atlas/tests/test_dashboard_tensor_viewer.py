"""Executable test for ATLAS-256 (dashboard/js/tensor_viewer.js).

Uses jsdom (installed via npm) to provide the DOM, then runs the real JS
module under Node.js and asserts tensor metadata rendering, formatting,
and filtering.
"""
import subprocess
import sys

TENSOR_VIEWER_JS = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\dashboard\js\tensor_viewer.js"

NODE_SCRIPT = r"""
import { JSDOM } from "jsdom";
import { TensorTableViewer, formatBytes, formatShape, normalizeDtype } from "file:///C:/Users/Kelly/Desktop/Projects/whisper_atlas/dashboard/js/tensor_viewer.js";
import assert from "node:assert/strict";

// --- formatBytes ---
assert.equal(formatBytes(0), "0 B");
assert.equal(formatBytes(512), "512 B");
assert.equal(formatBytes(1024), "1.0 KB");
assert.equal(formatBytes(1048576), "1.0 MB");
assert.equal(formatBytes(1073741824), "1.0 GB");
console.log("formatBytes OK");

// --- formatShape ---
assert.equal(formatShape([]), "scalar");
assert.equal(formatShape([4]), "4");
assert.equal(formatShape([2, 3]), "2 x 3");
assert.equal(formatShape([1, 2, 3, 4]), "1 x 2 x 3 x 4");
console.log("formatShape OK");

// --- normalizeDtype ---
assert.equal(normalizeDtype("f32"), "F32");
assert.equal(normalizeDtype("f16"), "F16");
assert.equal(normalizeDtype("bf16"), "BF16");
assert.equal(normalizeDtype("q4_0"), "Q4_0");
assert.equal(normalizeDtype("q8_0"), "Q8_0");
assert.equal(normalizeDtype("i8"), "I8");
assert.equal(normalizeDtype("unknown"), "UNKNOWN");
console.log("normalizeDtype OK");

// --- TensorTableViewer with jsdom container ---
const dom = new JSDOM("<!DOCTYPE html><html><body></body></html>");
globalThis.document = dom.window.document;
const container = document.createElement("div");
document.body.appendChild(container);
const viewer = new TensorTableViewer(container);

const tensors = [
  { name: "token_embd.weight", shape: [32000, 4096], dtype: "f32", byte_size: 524288000, shard: "0", format: "gguf" },
  { name: "layers.0.attn.wq.weight", shape: [4096, 4096], dtype: "q4_0", byte_size: 2097152, shard: "0", format: "gguf" },
  { name: "layers.0.attn.wk.weight", shape: [4096, 4096], dtype: "q4_0", byte_size: 2097152, shard: "1", format: "gguf" },
  { name: "model.layers.0.self_attn.q_proj.weight", shape: [4096, 4096], dtype: "f16", byte_size: 33554432, shard: "0", format: "safetensors" },
];

viewer.setTensors(tensors);
assert.equal(viewer.tensors.length, 4);

// Render all
const count = viewer.render();
assert.equal(count, 4);
assert.ok(container.innerHTML.includes("token_embd.weight"));
assert.ok(container.innerHTML.includes("32000 x 4096"));
assert.ok(container.innerHTML.includes("F32"));
assert.ok(container.innerHTML.includes("500.0 MB"));
assert.ok(container.innerHTML.includes("Q4_0"));
assert.ok(container.innerHTML.includes("safetensors"));

// Filter by format
viewer.setFilters({ format: "safetensors" });
const stCount = viewer.render();
assert.equal(stCount, 1);
assert.ok(container.innerHTML.includes("q_proj.weight"));
assert.ok(!container.innerHTML.includes("token_embd.weight"));

// Filter by dtype
viewer.setFilters({ dtype: "q4_0" });
const q4Count = viewer.render();
assert.equal(q4Count, 2);

// Filter by shard
viewer.setFilters({ shard: "1" });
const shardCount = viewer.render();
assert.equal(shardCount, 1);
assert.ok(container.innerHTML.includes("layers.0.attn.wk.weight"));

// Empty state
viewer.setFilters({ format: "nonexistent" });
const emptyCount = viewer.render();
assert.equal(emptyCount, 0);
assert.ok(container.innerHTML.includes("No tensors match the current filters."));

// Clear
viewer.clear();
assert.equal(container.innerHTML, "");

console.log("ATLAS-256 PASS: TensorTableViewer renders, formats, and filters tensor metadata");
"""

def main() -> int:
    res = subprocess.run(
        ["node", "--input-type=module", "-e", NODE_SCRIPT],
        capture_output=True,
        text=True,
        cwd=r"C:\Users\Kelly\Desktop\Projects\whisper_atlas",
    )
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
