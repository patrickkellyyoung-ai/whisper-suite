"""Node-backed behavioral tests for the APEX-138 activity timeline."""
from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

MODULE = (Path(__file__).resolve().parents[2] / "ui" / "js" / "timeline.js").as_uri()

NODE_CHECKS = r'''
import assert from "node:assert/strict";
import {
  ActivityTimelineStore, filterTimelineEvents, mountTimeline,
  normalizeActivityEvent, renderTimelineHTML, summarizeTimeline,
} from __MODULE__;

const events = [
  { event_id: "tool-1", event_type: "tool_call", agent_name: "Mira", tool_name: "search", status: "completed", occurred_at: "2026-04-01T10:00:00Z", message: "Found result" },
  { id: "run-1", type: "agent_step", agent: "Cody", status: "running", timestamp: "2026-04-01T10:02:00Z", summary: "Writing patch" },
  { id: "error-1", type: "tool_call", agent: "Mira", tool: "shell", status: "failed", timestamp: "2026-04-01T10:01:00Z", error: "<img src=x onerror=alert(1)>" },
];

const normalized = normalizeActivityEvent(events[0]);
assert.equal(normalized.id, "tool-1");
assert.equal(normalized.agent, "Mira");
assert.equal(normalized.tool, "search");
assert.equal(normalized.statusClass, "completed");

assert.deepEqual(summarizeTimeline(events), {
  total: 3, toolCalls: 2, failed: 1, active: 1, agents: 2,
  latest: Date.parse("2026-04-01T10:02:00Z"),
});
assert.deepEqual(filterTimelineEvents(events, { agent: "mira" }).map((e) => e.id), ["error-1", "tool-1"]);
assert.deepEqual(filterTimelineEvents(events, { status: "failed", query: "shell" }).map((e) => e.id), ["error-1"]);
assert.deepEqual(filterTimelineEvents(events, { since: "2026-04-01T10:01:00Z", limit: 1 }).map((e) => e.id), ["run-1"]);

const html = renderTimelineHTML(events, { agent: "Mira" });
assert.ok(html.includes("2 events · 2 tool calls · 1 failed"));
assert.ok(html.includes("Found result"));
assert.ok(!html.includes("<img src=x"), "untrusted event content must be escaped");
assert.ok(html.includes("&lt;img src=x onerror=alert(1)&gt;"));
assert.ok(html.includes('aria-live="polite"'));
assert.ok(renderTimelineHTML([]).includes("No activity to display."));

const container = { innerHTML: "" };
assert.deepEqual(mountTimeline(container, events, { status: "completed" }), {
  total: 1, toolCalls: 1, failed: 0, active: 0, agents: 1,
  latest: Date.parse("2026-04-01T10:00:00Z"),
});
assert.ok(container.innerHTML.includes("Found result"));
assert.throws(() => mountTimeline(null, events), TypeError);

const store = new ActivityTimelineStore({ maxEvents: 2 });
const deliveries = [];
const unsubscribe = store.subscribe((snapshot) => deliveries.push(snapshot.map((e) => e.id)));
store.add(events[0]);
store.add(events[1]);
store.add(events[2]);
assert.deepEqual(store.snapshot().map((e) => e.id), ["run-1", "error-1"]);
store.add({ ...events[1], summary: "Updated patch" });
assert.equal(store.snapshot().filter((e) => e.id === "run-1").length, 1);
assert.ok(deliveries.length >= 5);
unsubscribe();
store.clear();
assert.equal(store.snapshot().length, 0);
assert.throws(() => new ActivityTimelineStore({ maxEvents: 0 }), RangeError);
assert.throws(() => store.addMany({}), TypeError);

console.log("APEX138_TIMELINE_TEST_PASS");
'''


class TestActivityTimeline(unittest.TestCase):
    def test_live_filter_render_and_xss_safety(self) -> None:
        script = NODE_CHECKS.replace("__MODULE__", repr(MODULE))
        result = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("APEX138_TIMELINE_TEST_PASS", result.stdout)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestActivityTimeline)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print("APEX138_TIMELINE_TEST_PASS")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
