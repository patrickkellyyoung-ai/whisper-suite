"""Tests for APEX-136 (ui/js/roster.js)."""

import subprocess
import sys

NODE_SCRIPT = r"""
import { summarizeRoster, renderRosterHTML } from "file:///C:/Users/Kelly/Desktop/Projects/whisper_apex/ui/js/roster.js";
import assert from "node:assert/strict";

const agents = [
  { name: "Anita", role: "Operations", ticket: "APEX-136", status: "working" },
  { name: "Mira", role: "Builder", ticket: "", status: "idle" },
  { name: "Charlie", role: "QA", ticket: "", status: "offline" },
];

const summary = summarizeRoster(agents);
assert.deepEqual(summary, { total: 3, active: 1, idle: 1, offline: 1 });

const html = renderRosterHTML(agents);
assert.ok(html.includes("Active: 1 | Idle: 1 | Offline: 1"));
assert.ok(html.includes("Anita"));
assert.ok(html.includes("APEX-136"));
console.log("APEX-136 PASS: roster.js summary and HTML rendering verified");
"""


def test_roster_ui() -> None:
    res = subprocess.run(
        ["node", "--input-type=module", "-e", NODE_SCRIPT],
        capture_output=True,
        text=True,
    )
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    assert res.returncode == 0


if __name__ == "__main__":
    test_roster_ui()
