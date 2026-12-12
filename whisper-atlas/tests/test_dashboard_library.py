"""Executable test for ATLAS-253 (dashboard/js/library.js)."""

import subprocess
import sys

LIBRARY_JS = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\dashboard\js\library.js"

NODE_SCRIPT = r"""
import { filterModels, renderModelCardHTML } from "file:///C:/Users/Kelly/Desktop/Projects/whisper_atlas/dashboard/js/library.js";
import assert from "node:assert/strict";

const models = [
  { id: "m1", name: "Qwen2-0.5B", format: "gguf", arch: "qwen2", size_bytes: 524288000, source_status: "AVAILABLE", compatibility_stage: "INFERENCE_VERIFIED" },
  { id: "m2", name: "Llama-3-8B", format: "safetensors", arch: "llama", size_bytes: 8589934592, source_status: "MISSING", compatibility_stage: "DISCOVERED" },
  { id: "m3", name: "Qwen2-1.5B", format: "safetensors", arch: "qwen2", size_bytes: 1610612736, source_status: "AVAILABLE", compatibility_stage: "SUPPORTED" },
];

assert.equal(filterModels(models, { format: "gguf" }).length, 1);
assert.equal(filterModels(models, { format: "st" }).length, 2);
assert.equal(filterModels(models, { arch: "qwen2" }).length, 2);
assert.equal(filterModels(models, { availability: "AVAILABLE" }).length, 2);
assert.equal(filterModels(models, { format: "st", arch: "qwen2", availability: "AVAILABLE" })[0].id, "m3");

const html = renderModelCardHTML(models[0]);
assert.ok(html.includes("GGUF"));
assert.ok(html.includes("qwen2"));
assert.ok(html.includes("AVAILABLE"));
assert.ok(html.includes("INFERENCE_VERIFIED"));
console.log("ATLAS-253 PASS: library.js filters by format, arch, availability and renders badges");
"""


def main() -> int:
    res = subprocess.run(
        ["node", "--input-type=module", "-e", NODE_SCRIPT],
        capture_output=True,
        text=True,
    )
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
