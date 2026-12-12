"""Tests for ATLAS-425 (dashboard/js/phase2_compat.js)."""

import subprocess
import sys

NODE_SCRIPT = r"""
import { buildPhase2Badges, renderPhase2ModelBadgesHTML } from "file:///C:/Users/Kelly/Desktop/Projects/whisper_atlas/dashboard/js/phase2_compat.js";
import assert from "node:assert/strict";

const moe = buildPhase2Badges({
  id: "gemma-4-26b-a4b",
  arch: "gemma4",
  quant_types: ["Q4_K", "IQ4_XS"],
  num_experts: 128,
  supported: true,
});
assert.equal(moe.compatLabel, "COMPATIBLE");
const html = renderPhase2ModelBadgesHTML(moe);
assert.ok(html.includes("gemma4"));
assert.ok(html.includes("Q4_K"));
assert.ok(html.includes("128E MoE"));
assert.ok(html.includes("COMPATIBLE"));

const bad = renderPhase2ModelBadgesHTML({ id: "bad", arch: "mamba2", supported: false });
assert.ok(bad.includes("UNSUPPORTED"));
assert.ok(!bad.includes("COMPATIBLE"));
console.log("ATLAS-425 PASS: phase2_compat.js exports and DOM rendering verified");
"""


def test_dashboard_phase2_compat() -> None:
    res = subprocess.run(
        ["node", "--input-type=module", "-e", NODE_SCRIPT],
        capture_output=True,
        text=True,
    )
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    assert res.returncode == 0


if __name__ == "__main__":
    test_dashboard_phase2_compat()
