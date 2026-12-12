"""Tests for APEX-144 (ui/js/replay.js)."""

import subprocess
import sys

NODE_SCRIPT = r"""
import { createReplayState, stepReplay, renderReplayViewerHTML } from "file:///C:/Users/Kelly/Desktop/Projects/whisper_apex/ui/js/replay.js";
import assert from "node:assert/strict";

const frames = [
  { step_id: "s1", action: "read_file", output: "ok" },
  { step_id: "s2", action: "run_command", output: "PASS" },
];

let state = createReplayState(frames);
assert.equal(state.cursor, 0);
state = stepReplay(state, 1);
assert.equal(state.cursor, 1);

const html = renderReplayViewerHTML(state);
assert.ok(html.includes("Frame 2 / 2"));
assert.ok(html.includes("run_command"));
assert.ok(html.includes("PASS"));
console.log("APEX-144 PASS: replay.js stepping and frame rendering verified");
"""


def test_replay_ui() -> None:
    res = subprocess.run(
        ["node", "--input-type=module", "-e", NODE_SCRIPT],
        capture_output=True,
        text=True,
    )
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    assert res.returncode == 0


if __name__ == "__main__":
    test_replay_ui()
