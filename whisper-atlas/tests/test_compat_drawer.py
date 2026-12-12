"""Executable test for ATLAS-255 (dashboard/js/compat_drawer.js)."""

import subprocess
import sys

NODE_SCRIPT = r"""
import { COMPAT_STAGES, buildCompatModel, renderCompatDrawerHTML } from "file:///C:/Users/Kelly/Desktop/Projects/whisper_atlas/dashboard/js/compat_drawer.js";
import assert from "node:assert/strict";

assert.equal(COMPAT_STAGES.length, 6);

// Unsupported model must NEVER be marked runnable
const unsupported = buildCompatModel({
  model_id: "mystery-7b",
  stage: "METADATA_PARSED",
  supported: false,
  reasons: ["Unsupported architecture: mamba2"],
});
assert.equal(unsupported.runnable, false);
const htmlUnsupported = renderCompatDrawerHTML(unsupported);
assert.ok(htmlUnsupported.includes("NOT RUNNABLE"));
assert.ok(!htmlUnsupported.includes(">RUNNABLE<"));
assert.ok(htmlUnsupported.includes("Unsupported architecture: mamba2"));

// Verified supported model
const verified = buildCompatModel({
  model_id: "qwen2-0.5b",
  stage: "INFERENCE_VERIFIED",
  supported: true,
});
assert.equal(verified.runnable, true);
const htmlVerified = renderCompatDrawerHTML(verified);
assert.ok(htmlVerified.includes(">RUNNABLE<"));
console.log("ATLAS-255 PASS: compat_drawer.js renders 6-stage ladder and never marks unsupported runnable");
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
