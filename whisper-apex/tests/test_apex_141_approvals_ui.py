"""Tests for APEX-141 (ui/js/approvals.js)."""

import subprocess
import sys

NODE_SCRIPT = r"""
import { decideApproval, renderApprovalQueueHTML } from "file:///C:/Users/Kelly/Desktop/Projects/whisper_apex/ui/js/approvals.js";
import assert from "node:assert/strict";

const queue = [
  { id: "ap-1", action: "git push --force", target: "origin/main", risk: "high", status: "pending" },
  { id: "ap-2", action: "rm -rf build/", target: "workspace", risk: "medium", status: "pending" },
];

const htmlBefore = renderApprovalQueueHTML(queue);
assert.ok(htmlBefore.includes("Pending Approvals: 2"));
assert.ok(htmlBefore.includes("git push --force"));

const updated = decideApproval(queue, "ap-1", "rejected", "Force push forbidden");
assert.equal(updated[0].status, "rejected");
const htmlAfter = renderApprovalQueueHTML(updated);
assert.ok(htmlAfter.includes("Pending Approvals: 1"));
console.log("APEX-141 PASS: approvals.js decision & queue rendering verified");
"""


def test_approvals_ui() -> None:
    res = subprocess.run(
        ["node", "--input-type=module", "-e", NODE_SCRIPT],
        capture_output=True,
        text=True,
    )
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    assert res.returncode == 0


if __name__ == "__main__":
    test_approvals_ui()
