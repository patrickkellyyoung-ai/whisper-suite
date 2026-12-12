"""Tests for APEX-128 (ui/js/tasks.js)."""

import subprocess
import sys

NODE_SCRIPT = r"""
import { computeProgress, renderTaskQueueHTML } from "file:///C:/Users/Kelly/Desktop/Projects/whisper_apex/ui/js/tasks.js";
import assert from "node:assert/strict";

const tasks = [
  { id: "t1", title: "Init DB", status: "completed" },
  { id: "t2", title: "Run tests", status: "in_progress" },
  { id: "t3", title: "Publish", status: "pending" },
  { id: "t4", title: "Cleanup", status: "completed" },
];

const prog = computeProgress(tasks);
assert.equal(prog.total, 4);
assert.equal(prog.completed, 2);
assert.equal(prog.inProgress, 1);
assert.equal(prog.pending, 1);
assert.equal(prog.percent, 50);

const html = renderTaskQueueHTML(tasks);
assert.ok(html.includes("2/4 (50%)"));
assert.ok(html.includes("Init DB"));
assert.ok(html.includes("status-in_progress"));
console.log("APEX-128 PASS: tasks.js progress and queue rendering verified");
"""


def test_tasks_ui() -> None:
    res = subprocess.run(
        ["node", "--input-type=module", "-e", NODE_SCRIPT],
        capture_output=True,
        text=True,
    )
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    assert res.returncode == 0


if __name__ == "__main__":
    test_tasks_ui()
