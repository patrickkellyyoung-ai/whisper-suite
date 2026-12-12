"""APEX-140: Test blocked tasks & failure evidence panel at ui/js/failures.js.

Drives the real ES module under node: blocking, re-blocking (attempt/age
semantics), evidence normalisation and de-duplication, the evidence cap,
resolution history, SLA staleness, filters/grouping, urgency ordering and the
server payload.

Run: python tests/test_apex_140_failures.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAIL_JS = ROOT / "ui" / "js" / "failures.js"

NODE_SCRIPT = r"""
import { FailurePanelController, normaliseEvidence, DEFAULT_SLA_MS } from __URL__;

function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}

const T0 = 1_700_000_000_000;
let clock = T0;
const panel = new FailurePanelController({ now: () => clock, evidenceLimit: 3 });

// ---- 1. first block carries title/reason/severity/ask and evidence --------
{
  const entry = panel.block({
    id: "APEX-999",
    title: "  write hosts file ",
    reason: "permission",
    severity: "critical",
    detail: "EACCES on /etc/hosts",
    evidence: [
      { kind: "log", ref: "proc.stderr", excerpt: "EACCES: permission denied" },
      { kind: "log", ref: "proc.stderr", excerpt: "EACCES: permission denied" },
      { kind: "artifact", ref: "logs/build.txt" },
      { kind: "bogus", excerpt: "" },
    ],
  });
  assert(entry.state === "blocked" && entry.attempts === 1, "first block: " + JSON.stringify(entry.attempts));
  assert(entry.title === "write hosts file", "title trimmed");
  assert(entry.ask === "grant the missing permission, then retry", "default ask: " + entry.ask);
  assert(entry.evidence.length === 2, "duplicate evidence collapsed: " + entry.evidence.length);
  assert(entry.evidence[0].kind === "log" && entry.evidence[0].at === T0, "evidence timestamped");
  assert(normaliseEvidence({}) === null, "empty evidence dropped");
  assert(normaliseEvidence({ kind: "weird", ref: "r" }).kind === "message", "unknown kind -> message");
  assert(normaliseEvidence({ excerpt: "x".repeat(5000) }).excerpt.length === 4000, "excerpt capped");
}

// ---- 2. re-blocking keeps the original age and counts attempts ------------
{
  clock = T0 + 60_000;
  const again = panel.block({
    id: "APEX-999",
    reason: "permission",
    severity: "critical",
    detail: "",
    evidence: [{ kind: "command", excerpt: "sudo chmod 644 /etc/hosts" }],
  });
  assert(again.attempts === 2, "attempts bumped: " + again.attempts);
  assert(again.blockedAt === T0, "original blockedAt preserved: " + again.blockedAt);
  assert(again.updatedAt === T0 + 60_000, "updatedAt refreshed");
  assert(again.severity === "critical", "severity updated");
  assert(again.detail === "EACCES on /etc/hosts", "blank detail does not erase the old one");
  assert(again.evidence.some((e) => e.kind === "command"), "new evidence merged");
  assert(panel.size === 1, "re-block does not duplicate the task");
}

// ---- 3. evidence cap counts what it drops --------------------------------
{
  for (let i = 0; i < 5; i += 1) {
    clock += 1000;
    panel.addEvidence("APEX-999", { kind: "log", ref: "retry-" + i, excerpt: "timeout " + i });
  }
  const entry = panel.get("APEX-999");
  assert(entry.evidence.length === 3, "evidence capped: " + entry.evidence.length);
  assert(entry.evidenceDropped === 5, "dropped evidence counted: " + entry.evidenceDropped);
  assert(entry.evidence[entry.evidence.length - 1].ref === "retry-4", "newest evidence kept");
  assert(panel.addEvidence("nope", { excerpt: "x" }) === null, "unknown task id");
}

// ---- 4. more tasks, urgency ordering, grouping, filters ------------------
{
  clock = T0 + 120_000;
  panel.block({ id: "APEX-777", title: "needs spec", reason: "missing_info", severity: "low" });
  panel.block({ id: "APEX-888", title: "waiting on dep", reason: "dependency", severity: "high",
                evidence: [{ kind: "message", excerpt: "package foo not installed" }] });

  const order = panel.blocked().map((t) => t.id);
  assert(order[0] === "APEX-999" && order[1] === "APEX-777", "oldest first, ties by id: " + order);
  assert(panel.next().id === "APEX-999", "highest severity, then oldest: " + panel.next().id);

  const groups = panel.groupByReason();
  assert(groups.permission.length === 1 && groups.dependency.length === 1 && groups.missing_info.length === 1,
    JSON.stringify(groups));
  assert(groups.budget.length === 0, "empty reason group kept");

  assert(panel.filter({ reason: "dependency" }).map((t) => t.id).join() === "APEX-888", "reason filter");
  assert(panel.filter({ severity: "high" }).length === 1, "severity filter");
  assert(panel.filter({ query: "EACCES" }).length === 1, "query hits detail");
  assert(panel.filter({ query: "retry-4" }).length === 1, "query hits evidence ref");
  assert(panel.filter({ state: "resolved" }).length === 0, "state filter");

  const summary = panel.summary();
  assert(summary.total === 3 && summary.blocked === 3 && summary.resolved === 0, JSON.stringify(summary));
  assert(summary.bySeverity.high === 1 && summary.bySeverity.low === 1 && summary.bySeverity.critical === 1,
    JSON.stringify(summary.bySeverity));
  assert(summary.oldestId === "APEX-999" && summary.oldestAgeMs === 120_000, "oldest age: " + summary.oldestAgeMs);
  assert(summary.nextId === "APEX-999" && summary.nextAsk.includes("permission"), "next ask: " + summary.nextAsk);
  assert(summary.evidence === 4, "evidence summed: " + summary.evidence);
}

// ---- 5. SLA staleness uses per-severity budgets --------------------------
{
  clock = T0 + 20 * 60 * 1000; // 20 min after the critical block (SLA 15 min)
  const stale = panel.stale().map((t) => t.id);
  assert(stale.includes("APEX-999"), "critical block is stale: " + stale);
  assert(!stale.includes("APEX-777"), "low block is not stale yet: " + stale);
  assert(panel.summary().stale === 1, "stale counted: " + panel.summary().stale);

  let customClock = T0;
  const custom = new FailurePanelController({ now: () => customClock, slaMs: { low: 500 } });
  custom.block({ id: "L1", severity: "low" });
  customClock = T0 + 600;
  assert(custom.stale().length === 1, "custom SLA honoured");
  customClock = T0 + 400;
  assert(custom.stale().length === 0, "custom SLA not premature");
  assert(DEFAULT_SLA_MS.critical === 15 * 60 * 1000, "defaults exported");

  clock = T0 + 25 * 60 * 60 * 1000;
  assert(panel.stale().length === 3, "everything stale after a day: " + panel.stale().length);
}

// ---- 6. resolution keeps history; re-block starts a new window ----------
{
  clock = T0 + 30 * 60 * 60 * 1000;
  const resolvedAt = clock;
  const done = panel.unblock("APEX-888", "  installed foo  ");
  assert(done.state === "resolved" && done.resolution === "installed foo", "resolution trimmed");
  assert(done.resolvedAt === resolvedAt && panel.unblock("APEX-888") === null, "double resolve refused");
  assert(panel.unblock("missing") === null, "unknown resolve");

  assert(panel.blocked().length === 2 && panel.resolved().length === 1, "resolved leaves the blocked list");
  const payload = panel.toPayload();
  assert(payload.blocked.length === 2 && payload.resolved[0].id === "APEX-888", "payload split");
  assert(payload.resolved[0].resolution === "installed foo", "payload resolution");
  assert(payload.summary.blocked === 2, "payload summary");
  assert(payload.generatedAt === clock, "payload timestamp");

  clock += 1000;
  const reopened = panel.block({ id: "APEX-888", reason: "dependency", severity: "medium" });
  assert(reopened.state === "blocked" && reopened.resolution === null, "re-block reopens");
  assert(reopened.blockedAt === clock && reopened.attempts === 2, "new window, attempts kept: " + reopened.attempts);
  assert(reopened.evidence.length === 1, "old evidence preserved across reopening");
  assert(panel.resolved().length === 0, "no longer resolved");
}

// ---- 7. validation -------------------------------------------------------
{
  let threw = false;
  try {
    panel.block({ title: "no id" });
  } catch (err) {
    threw = err instanceof TypeError;
  }
  assert(threw, "missing id must throw TypeError");
}

console.log("APEX140_FAILURES_OK");
"""


def test_module_exports() -> None:
    source = FAIL_JS.read_text(encoding="utf-8")
    for symbol in ("export class FailurePanelController", "export function normaliseEvidence",
                   "export const REASONS", "export const DEFAULT_SLA_MS"):
        assert symbol in source, f"missing {symbol}"


def test_failures_panel_under_node() -> None:
    assert FAIL_JS.exists(), f"missing {FAIL_JS}"
    script = NODE_SCRIPT.replace("__URL__", repr(FAIL_JS.as_uri()))
    result = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
    print(result.stdout, end="")
    assert result.returncode == 0, result.stderr
    assert "APEX140_FAILURES_OK" in result.stdout


def main() -> int:
    test_module_exports()
    test_failures_panel_under_node()
    print("APEX-140 PASS: blocking, evidence dedupe/cap, resolution history, SLA staleness, "
          "urgency ordering and payload verified under node")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
