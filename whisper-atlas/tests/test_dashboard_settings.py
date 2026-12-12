"""Executable test for ATLAS-266 (dashboard/js/settings.js)."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_JS = ROOT / "dashboard" / "js" / "settings.js"

NODE_SCRIPT = r"""
import { RuntimeConfig, SettingsController, validateLogLevel, validateMaxQueue, validatePort, validateBackend, HOT_FIELDS, RESTART_FIELDS } from "file:///C:/Users/Kelly/Desktop/Projects/whisper_atlas/dashboard/js/settings.js";
import assert from "node:assert/strict";

// --- Field classification matches backend contract ---
assert.deepEqual(HOT_FIELDS, ["log_level", "max_queue"]);
assert.deepEqual(RESTART_FIELDS, ["port", "backend"]);

// --- Validation ---
assert.equal(validateLogLevel("DEBUG"), "DEBUG");
assert.throws(() => validateLogLevel("TRACE"), /log_level must be one of/);
assert.equal(validateMaxQueue(128), 128);
assert.throws(() => validateMaxQueue(0), /positive integer/);
assert.throws(() => validateMaxQueue(-1), /positive integer/);
assert.equal(validatePort(9090), 9090);
assert.throws(() => validatePort(70000), /1\.\.65535/);
assert.equal(validateBackend("cuda"), "cuda");
assert.throws(() => validateBackend(""), /non-empty string/);

// --- Hot fields update live ---
const rc1 = new RuntimeConfig({ log_level: "INFO", max_queue: 64, port: 8000, backend: "cpu" });
const res1 = rc1.reload({ log_level: "DEBUG", max_queue: 128, port: 8000, backend: "cpu" });
assert.equal(res1.restart_required, false);
assert.deepEqual(res1.applied, { log_level: "DEBUG", max_queue: 128 });
assert.equal(rc1.get("log_level"), "DEBUG");
assert.equal(rc1.get("max_queue"), 128);

// --- Restart field blocks all mutation (all-or-nothing) ---
const rc2 = new RuntimeConfig({ log_level: "INFO", max_queue: 64, port: 8000, backend: "cpu" });
const res2 = rc2.reload({ log_level: "ERROR", max_queue: 999, port: 9090, backend: "cuda" });
assert.equal(res2.restart_required, true);
assert.deepEqual(res2.pending_restart, { port: 9090, backend: "cuda" });
assert.deepEqual(res2.applied, {});
assert.equal(rc2.get("log_level"), "INFO", "hot field must NOT mutate when restart present");
assert.equal(rc2.get("max_queue"), 64);
assert.equal(rc2.get("port"), 8000);
assert.equal(rc2.get("backend"), "cpu");

// --- Backend-only change requires restart ---
const rc3 = new RuntimeConfig();
const res3 = rc3.reload({ backend: "cuda" });
assert.equal(res3.restart_required, true);
assert.equal(rc3.get("backend"), "cpu");

// --- No-change is noop ---
const rc4 = new RuntimeConfig();
const res4 = rc4.reload({ log_level: "INFO", max_queue: 64 });
assert.equal(res4.restart_required, false);
assert.deepEqual(res4.applied, {});

// --- Invalid values rejected without mutation ---
const rc5 = new RuntimeConfig();
assert.throws(() => rc5.reload({ log_level: "TRACE" }));
assert.equal(rc5.get("log_level"), "INFO");
assert.throws(() => rc5.reload({ max_queue: 0 }));
assert.equal(rc5.get("max_queue"), 64);
assert.throws(() => rc5.reload({ port: 70000 }));
assert.equal(rc5.get("port"), 8000);

// --- Unknown field rejected ---
const rc6 = new RuntimeConfig();
assert.throws(() => rc6.reload({ nonsense: 1 }), /unknown config field/);
assert.equal(rc6.get("log_level"), "INFO");

// --- SettingsController SSE throttle + render ---
const els = {
  logLevel: { textContent: "" },
  maxQueue: { textContent: "" },
  port: { textContent: "" },
  backend: { textContent: "" },
};
const sc = new SettingsController(els, { throttleMs: 2000 });
const ok1 = sc.applyConfig({ log_level: "DEBUG", max_queue: 256, port: 11435, backend: "cuda" }, 1000);
assert.equal(ok1, true);
assert.equal(els.logLevel.textContent, "DEBUG");
assert.equal(els.maxQueue.textContent, "256");
assert.equal(els.port.textContent, "11435");
assert.equal(els.backend.textContent, "cuda");

// Throttled within window
const ok2 = sc.applyConfig({ log_level: "ERROR" }, 2000);
assert.equal(ok2, false, "Expected throttle to skip update at +1000ms");
assert.equal(els.logLevel.textContent, "DEBUG");

// Applied after window
const ok3 = sc.applyConfig({ log_level: "ERROR" }, 3000);
assert.equal(ok3, true);
assert.equal(els.logLevel.textContent, "ERROR");

console.log("ATLAS-266 PASS: settings.js hot-reload contract matches backend (log_level/max_queue live, port/backend restart-gated, all-or-nothing).");
"""


def main() -> int:
    assert SETTINGS_JS.exists(), f"Missing {SETTINGS_JS}"
    res = subprocess.run(
        ["node", "--input-type=module", "-e", NODE_SCRIPT],
        capture_output=True,
        text=True,
    )
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
