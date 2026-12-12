"""Tests for APEX-139 (ui/js/resources.js)."""

import subprocess
import sys

NODE_SCRIPT = r"""
import { aggregateResources, renderResourcesHTML } from "file:///C:/Users/Kelly/Desktop/Projects/whisper_apex/ui/js/resources.js";
import assert from "node:assert/strict";

const events = [
  { tokens: 1200, latency_ms: 150, cost_usd: 0.02 },
  { tokens: 800, latency_ms: 250, cost_usd: 0.03 },
];

const stats = aggregateResources(events, 1.0);
assert.equal(stats.totalTokens, 2000);
assert.equal(stats.avgLatencyMs, 200);
assert.equal(stats.totalCostUsd, 0.05);
assert.equal(stats.overBudget, false);

const html = renderResourcesHTML(events, 0.04);
assert.ok(html.includes("OVER BUDGET"));
assert.ok(html.includes("2000"));
assert.ok(html.includes("200 ms"));
console.log("APEX-139 PASS: resources.js aggregation and budget rendering verified");
"""


def test_resources_ui() -> None:
    res = subprocess.run(
        ["node", "--input-type=module", "-e", NODE_SCRIPT],
        capture_output=True,
        text=True,
    )
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    assert res.returncode == 0


if __name__ == "__main__":
    test_resources_ui()
