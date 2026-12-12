/**
 * APEX-135: Build & test results panel.
 *
 * The shell streams build commands and test suites while they run, then has to
 * present an honest verdict. This controller owns that presentation model:
 *
 *  - `startRun()` opens a run record (build or test) with a monotonic id;
 *  - `appendOutput()` keeps a *bounded* console tail (dropped lines are
 *    counted, never silently lost);
 *  - `finishRun()` derives the run status from the real evidence — timeout,
 *    error, non-zero exit code, or any failed/errored test — not from a flag
 *    the caller might get wrong;
 *  - diagnostics and tests are normalised on the way in (bad line numbers
 *    dropped, empty messages dropped, unknown severities kept as "note"), so
 *    rendering never has to defend itself;
 *  - `summary()`, `filterRuns()`, `failures()` and `progress()` are pure
 *    derivations over the run list.
 *
 * No DOM access: the panel is a data model the shell renders.
 */

export const RUN_KINDS = Object.freeze(["build", "test"]);
export const RUN_STATUSES = Object.freeze(["running", "passed", "failed", "error", "timed_out"]);
export const TEST_STATUSES = Object.freeze(["passed", "failed", "skipped", "error"]);
export const SEVERITIES = Object.freeze(["error", "warning", "note"]);

const DEFAULT_OUTPUT_LIMIT = 400;

function text(value, fallback = "") {
  return typeof value === "string" ? value : fallback;
}

function count(value, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) && n >= 0 ? Math.floor(n) : fallback;
}

function positiveInt(value) {
  const n = Number(value);
  return Number.isInteger(n) && n >= 1 ? n : null;
}

/** Normalise one compiler/problem line. */
export function normaliseDiagnostic(raw) {
  const src = raw && typeof raw === "object" ? raw : {};
  const severity = SEVERITIES.includes(src.severity) ? src.severity : "note";
  const message = text(src.message).trim();
  if (!message) return null;
  return {
    file: text(src.file).trim() || null,
    line: positiveInt(src.line),
    column: positiveInt(src.column),
    severity,
    message,
    code: text(src.code).trim() || null,
    tool: text(src.tool).trim() || "generic",
  };
}

/** Normalise one test case result. */
export function normaliseTest(raw) {
  const src = raw && typeof raw === "object" ? raw : {};
  const name = text(src.name || src.test || src.nodeid).trim();
  if (!name) return null;
  const status = TEST_STATUSES.includes(src.status) ? src.status : "error";
  return {
    name,
    status,
    durationMs: count(src.durationMs ?? src.duration_ms, 0),
    message: text(src.message).trim(),
  };
}

export class BuildPanelController {
  constructor({ outputLimit = DEFAULT_OUTPUT_LIMIT, now = () => Date.now() } = {}) {
    this.outputLimit = Math.max(1, count(outputLimit, DEFAULT_OUTPUT_LIMIT));
    this.now = now;
    this.runs = [];
    this._nextId = 1;
  }

  get activeRuns() {
    return this.runs.filter((r) => r.status === "running");
  }

  startRun({ kind = "build", label = "", argv = [], cwd = "" } = {}) {
    if (!RUN_KINDS.includes(kind)) throw new TypeError(`unknown run kind: ${kind}`);
    const run = {
      id: this._nextId++,
      kind,
      label: text(label).trim() || `${kind} run`,
      argv: Array.isArray(argv) ? argv.map((a) => String(a)) : [],
      cwd: text(cwd).trim(),
      status: "running",
      startedAt: this.now(),
      finishedAt: null,
      durationS: null,
      exitCode: null,
      timedOut: false,
      error: null,
      output: [],
      outputDropped: 0,
      diagnostics: [],
      tests: [],
    };
    this.runs.push(run);
    return run;
  }

  getRun(id) {
    return this.runs.find((r) => r.id === id) ?? null;
  }

  appendOutput(id, chunk, { stream = "stdout" } = {}) {
    const run = this.getRun(id);
    if (!run) return null;
    if (run.status !== "running") return run.output;
    const lines = String(chunk ?? "").replace(/\r\n/g, "\n").split("\n");
    if (lines.length && lines[lines.length - 1] === "") lines.pop();
    for (const line of lines) {
      run.output.push({ stream: stream === "stderr" ? "stderr" : "stdout", text: line });
      if (run.output.length > this.outputLimit) {
        run.output.shift();
        run.outputDropped += 1;
      }
    }
    return run.output;
  }

  /**
   * Close a run with its real evidence.
   * @returns the finished run, or null when unknown/ already finished
   */
  finishRun(id, result = {}) {
    const run = this.getRun(id);
    if (!run || run.status !== "running") return null;

    const diagnostics = (Array.isArray(result.diagnostics) ? result.diagnostics : [])
      .map(normaliseDiagnostic)
      .filter(Boolean);
    const tests = (Array.isArray(result.tests) ? result.tests : [])
      .map(normaliseTest)
      .filter(Boolean);

    const exitCode = Number.isInteger(result.exitCode) ? result.exitCode : null;
    const timedOut = result.timedOut === true;
    const error = text(result.error).trim() || null;
    const failedTests = tests.filter((t) => t.status === "failed" || t.status === "error").length;

    // A run is only "passed" when there is positive evidence: an exit status of
    // zero and no failing test. Missing exit status is reported as an error.
    let status;
    if (timedOut) status = "timed_out";
    else if (error) status = "error";
    else if (exitCode !== null && exitCode !== 0) status = "failed";
    else if (failedTests > 0) status = "failed";
    else if (exitCode === null) status = "error";
    else status = "passed";

    // Capture the final stdout/stderr while the run is still open for streaming.
    if (result.stdout) this.appendOutput(id, result.stdout, { stream: "stdout" });
    if (result.stderr) this.appendOutput(id, result.stderr, { stream: "stderr" });

    run.status = status;
    run.finishedAt = this.now();
    run.durationS = Number.isFinite(Number(result.durationS))
      ? Math.max(0, Number(result.durationS))
      : Math.max(0, (run.finishedAt - run.startedAt) / 1000);
    run.exitCode = exitCode;
    run.timedOut = timedOut;
    run.error = error;
    run.diagnostics = diagnostics;
    run.tests = tests;
    return run;
  }

  filterRuns({ status = null, kind = null, query = "" } = {}) {
    const q = text(query).trim().toLowerCase();
    return this.runs.filter((run) => {
      if (status && run.status !== status) return false;
      if (kind && run.kind !== kind) return false;
      if (!q) return true;
      return (
        run.label.toLowerCase().includes(q) ||
        run.argv.join(" ").toLowerCase().includes(q) ||
        run.diagnostics.some((d) => d.message.toLowerCase().includes(q))
      );
    });
  }

  /** Progress in [0,1] for a test run, or null when it cannot be known. */
  progress(id, { completed = null, total = null } = {}) {
    const run = this.getRun(id);
    if (!run) return null;
    if (run.status !== "running") return 1;
    const done = count(completed, NaN);
    const all = count(total, NaN);
    if (Number.isFinite(done) && Number.isFinite(all) && all > 0) {
      return Math.max(0, Math.min(1, done / all));
    }
    return null;
  }

  /**
   * Failures worth a human's attention: diagnostics ordered error > warning >
   * note then file/line, followed by failed/errored tests.
   */
  failures() {
    const severityRank = { error: 0, warning: 1, note: 2 };
    const diags = [];
    const tests = [];
    for (const run of this.runs) {
      for (const d of run.diagnostics) {
        if (d.severity === "note") continue;
        diags.push({ runId: run.id, runLabel: run.label, ...d });
      }
      for (const t of run.tests) {
        if (t.status === "failed" || t.status === "error") {
          tests.push({ runId: run.id, runLabel: run.label, ...t });
        }
      }
    }
    diags.sort(
      (a, b) =>
        severityRank[a.severity] - severityRank[b.severity] ||
        String(a.file ?? "~").localeCompare(String(b.file ?? "~")) ||
        (a.line ?? 0) - (b.line ?? 0) ||
        a.message.localeCompare(b.message),
    );
    tests.sort((a, b) => a.runLabel.localeCompare(b.runLabel) || a.name.localeCompare(b.name));
    return { diagnostics: diags, tests, total: diags.length + tests.length };
  }

  summary() {
    const byStatus = {};
    for (const s of RUN_STATUSES) byStatus[s] = 0;
    let durationS = 0;
    const tests = { total: 0, passed: 0, failed: 0, skipped: 0, error: 0 };
    let diagnostics = 0;
    let truncated = 0;

    for (const run of this.runs) {
      byStatus[run.status] += 1;
      durationS += run.durationS ?? 0;
      diagnostics += run.diagnostics.length;
      if (run.outputDropped > 0) truncated += 1;
      for (const t of run.tests) {
        tests.total += 1;
        if (Object.prototype.hasOwnProperty.call(tests, t.status)) tests[t.status] += 1;
      }
    }
    const fails = this.failures();
    return {
      runs: this.runs.length,
      byStatus,
      durationS: Math.round(durationS * 1000) / 1000,
      tests,
      diagnostics,
      runsWithTruncatedOutput: truncated,
      failures: fails.total,
    };
  }

  /** One-line result for the status bar. */
  describe(id) {
    const run = this.getRun(id);
    if (!run) return "unknown run";
    if (run.status === "running") return `${run.label}: running`;
    const secs = (run.durationS ?? 0).toFixed(2);
    if (run.status === "passed") {
      const suffix = run.tests.length ? `, ${run.tests.length} test(s)` : "";
      return `${run.label}: passed in ${secs}s${suffix}`;
    }
    if (run.status === "timed_out") return `${run.label}: timed out after ${secs}s`;
    if (run.status === "error") return `${run.label}: could not run (${run.error ?? "unknown error"})`;
    const fails = run.tests.filter((t) => t.status === "failed" || t.status === "error").length;
    const diag = run.diagnostics.filter((d) => d.severity === "error").length;
    return `${run.label}: FAILED in ${secs}s (${diag} error(s), ${fails} failing test(s))`;
  }
}
