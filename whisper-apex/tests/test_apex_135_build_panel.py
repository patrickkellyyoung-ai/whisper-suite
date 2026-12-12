"""APEX-135: Test build & test results panel at ui/js/build_panel.js.

Executes the real ES module under node and drives the full lifecycle:
start -> stream output -> finish with real diagnostics/tests -> derive
summary, progress, filters and failure ordering. Status derivation is checked
against each evidence path (exit code, failing test, timeout, missing exit).

Run: python tests/test_apex_135_build_panel.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PANEL_JS = ROOT / "ui" / "js" / "build_panel.js"

NODE_SCRIPT = r"""
import {
  BuildPanelController,
  normaliseDiagnostic,
  normaliseTest,
} from __URL__;

function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}

const T0 = 1_700_000_000_000;
let clock = T0;
const panel = new BuildPanelController({ outputLimit: 5, now: () => clock });

// ---- 1. build run: bounded output, diagnostics, status from exit code ------
{
  const run = panel.startRun({ kind: "build", label: "cargo build", argv: ["cargo", "build"], cwd: "/w" });
  assert(run.id === 1 && run.status === "running", "run opens");
  assert(panel.activeRuns.length === 1, "active run tracked");

  panel.appendOutput(run.id, "line1\nline2\nline3\n");
  panel.appendOutput(run.id, "err1\nerr2\n", { stream: "stderr" });
  panel.appendOutput(run.id, "line4\nline5\nline6\nline7");
  assert(run.output.length === 5, "output bounded: " + run.output.length);
  assert(run.outputDropped === 4, "dropped lines counted: " + run.outputDropped);
  assert(run.output[run.output.length - 1].text === "line7", "newest line kept");
  assert(run.output.every((l) => l.stream === "stdout" || l.stream === "stderr"), "stream tagged");

  clock = T0 + 2_500;
  const finished = panel.finishRun(run.id, {
    exitCode: 101,
    durationS: 2.5,
    diagnostics: [
      { file: "src/main.rs", line: 12, column: 5, severity: "error", message: "cannot find value `x`", code: "E0425" },
      { file: "src/lib.rs", line: 0, severity: "warning", message: "unused import" },
      { file: null, line: null, severity: "bogus", message: "  note text  " },
      { file: "src/ok.rs", line: 3, severity: "error", message: "   " },
      { message: "" },
    ],
  });
  assert(finished.status === "failed", "non-zero exit is failed: " + finished.status);
  assert(finished.durationS === 2.5, "reported duration kept");
  assert(finished.diagnostics.length === 3, "empty diagnostics dropped: " + finished.diagnostics.length);
  const d0 = finished.diagnostics[0];
  assert(d0.file === "src/main.rs" && d0.line === 12 && d0.column === 5 && d0.code === "E0425", "diag kept");
  assert(finished.diagnostics[1].line === null, "line 0 normalised to null");
  assert(finished.diagnostics[2].severity === "note" && finished.diagnostics[2].message === "note text",
    "unknown severity -> note, trimmed");
  assert(panel.finishRun(run.id, { exitCode: 0 }) === null, "cannot finish twice");
}

// ---- 2. test run: statuses, progress, honest failure ----------------------
{
  clock = T0 + 10_000;
  const run = panel.startRun({ kind: "test", label: "pytest", argv: ["pytest", "-q"] });
  assert(panel.progress(run.id) === null, "unknown progress is null");
  assert(panel.progress(run.id, { completed: 2, total: 8 }) === 0.25, "progress from counts");
  assert(panel.progress(run.id, { completed: 9, total: 8 }) === 1, "progress clamped");

  clock = T0 + 12_000;
  const finished = panel.finishRun(run.id, {
    exitCode: 0,
    tests: [
      { name: "tests/test_a.py::test_one", status: "passed", durationMs: 12 },
      { name: "tests/test_a.py::test_two", status: "failed", durationMs: 3, message: "assert 1 == 2" },
      { name: "tests/test_b.py::test_skip", status: "skipped" },
      { name: "", status: "passed" },
      { name: "tests/test_c.py::test_err", status: "error", message: "fixture exploded" },
    ],
    stdout: "3 passed, 1 failed\n",
  });
  assert(finished.status === "failed", "failing test overrides exit 0: " + finished.status);
  assert(finished.tests.length === 4, "unnamed test dropped");
  assert(finished.durationS === 2, "duration derived from clock");
  assert(finished.output[finished.output.length - 1].text === "3 passed, 1 failed", "stdout captured");
  assert(panel.progress(run.id) === 1, "finished run is complete");
  assert(panel.describe(run.id).includes("FAILED"), "describe failure: " + panel.describe(run.id));

  clock = T0 + 20_000;
  const green = panel.startRun({ kind: "test", label: "unit suite" });
  clock = T0 + 21_500;
  const ok = panel.finishRun(green.id, { exitCode: 0, tests: [{ name: "t::a", status: "passed" }] });
  assert(ok.status === "passed", "green suite passes");
  assert(panel.describe(green.id) === "unit suite: passed in 1.50s, 1 test(s)", panel.describe(green.id));
}

// ---- 3. timeout / error / missing exit are not successes ------------------
{
  const timeoutRun = panel.startRun({ kind: "build", label: "slow build" });
  const timedOut = panel.finishRun(timeoutRun.id, { timedOut: true, exitCode: 0, durationS: 30 });
  assert(timedOut.status === "timed_out", "timeout wins: " + timedOut.status);
  assert(panel.describe(timeoutRun.id).includes("timed out"), panel.describe(timeoutRun.id));

  const missing = panel.startRun({ kind: "build", label: "no tool" });
  const errored = panel.finishRun(missing.id, { error: "toolchain not installed" });
  assert(errored.status === "error", "missing exit status is error: " + errored.status);
  assert(panel.describe(missing.id).includes("toolchain not installed"), panel.describe(missing.id));

  const noExit = panel.startRun({ kind: "test", label: "harness" });
  const unknown = panel.finishRun(noExit.id, { tests: [] });
  assert(unknown.status === "error", "no exit status cannot pass: " + unknown.status);
}

// ---- 4. failures ordering, filters and summary ---------------------------
{
  clock = T0 + 40_000;
  const lint = panel.startRun({ kind: "build", label: "lint" });
  assert(lint.id === 7, "ids are monotonic: " + lint.id);
  panel.finishRun(lint.id, {
    exitCode: 1,
    diagnostics: [
      { file: "b.py", line: 9, severity: "warning", message: "unused var" },
      { file: "a.py", line: 20, severity: "error", message: "syntax error" },
      { file: "a.py", line: 2, severity: "error", message: "missing import" },
      { file: "c.py", line: 1, severity: "note", message: "hint only" },
    ],
  });

  const fails = panel.failures();
  // failures() spans every run, so the cargo diagnostics come along too.
  assert(fails.diagnostics.length === 5, "notes excluded: " + JSON.stringify(fails.diagnostics));
  assert(!fails.diagnostics.some((d) => d.severity === "note"), "note severity never surfaces");
  assert(fails.diagnostics[0].message === "missing import", "errors before warnings, then file/line");
  assert(fails.diagnostics[1].message === "syntax error", "same file sorted by line");
  assert(fails.diagnostics[2].file === "src/main.rs", "remaining error before any warning");
  assert(fails.diagnostics[3].severity === "warning" && fails.diagnostics[4].severity === "warning", "warnings last");
  assert(fails.tests.length === 2, "failed + errored tests surfaced: " + fails.tests.length);
  assert(fails.total === 7, "failure total: " + fails.total);

  const summary = panel.summary();
  assert(summary.runs === 7, "runs counted: " + summary.runs);
  assert(summary.byStatus.failed === 3, "failed count: " + summary.byStatus.failed);
  assert(summary.byStatus.passed === 1 && summary.byStatus.timed_out === 1 && summary.byStatus.error === 2,
    JSON.stringify(summary.byStatus));
  assert(summary.tests.total === 5, "tests counted across runs");
  assert(summary.tests.passed === 2 && summary.tests.failed === 1 && summary.tests.error === 1 && summary.tests.skipped === 1,
    JSON.stringify(summary.tests));
  assert(summary.failures === 7, "summary failure count");
  assert(summary.runsWithTruncatedOutput === 1, "truncation reported");

  assert(panel.filterRuns({ kind: "test" }).length === 3, "filter by kind");
  assert(panel.filterRuns({ status: "failed" }).length === 3, "filter by status");
  assert(panel.filterRuns({ query: "syntax" }).length === 1, "filter by diagnostic text");
  assert(panel.filterRuns({ query: "cargo" }).length === 1, "filter matches argv");
  assert(panel.activeRuns.length === 0, "nothing left running");
  assert(panel.describe(999) === "unknown run", "unknown id");

  // Normaliser edge cases are real functions, not assumptions.
  assert(normaliseDiagnostic({ message: "x" }).severity === "note", "default severity note");
  assert(normaliseDiagnostic({}) === null, "no message -> dropped");
  assert(normaliseTest({ name: "n", status: "weird" }).status === "error", "unknown test status -> error");
  assert(normaliseTest({ name: "  " }) === null, "blank test name dropped");
}

// ---- 5. invalid run kinds are refused -----------------------------------
{
  let threw = false;
  try {
    panel.startRun({ kind: "deploy" });
  } catch (err) {
    threw = err instanceof TypeError;
  }
  assert(threw, "unknown kind must throw TypeError");
}

console.log("APEX135_BUILD_PANEL_OK");
"""


def test_panel_exports() -> None:
    source = PANEL_JS.read_text(encoding="utf-8")
    for symbol in ("export class BuildPanelController", "export function normaliseDiagnostic",
                   "export function normaliseTest", "export const RUN_STATUSES"):
        assert symbol in source, f"missing {symbol}"


def test_build_panel_under_node() -> None:
    assert PANEL_JS.exists(), f"missing {PANEL_JS}"
    script = NODE_SCRIPT.replace("__URL__", repr(PANEL_JS.as_uri()))
    result = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True)
    print(result.stdout, end="")
    assert result.returncode == 0, result.stderr
    assert "APEX135_BUILD_PANEL_OK" in result.stdout


def main() -> int:
    test_panel_exports()
    test_build_panel_under_node()
    print("APEX-135 PASS: build/test lifecycle, bounded output, status derivation, "
          "failure ordering and summary verified under node")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
