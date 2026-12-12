"""ATLAS-252: Smoke test for dashboard/js/topbar.js."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOPBAR_JS = ROOT / "dashboard" / "js" / "topbar.js"


def main() -> int:
    assert TOPBAR_JS.exists(), f"Missing {TOPBAR_JS}"
    node_script = f"""
import {{ TopbarController, formatVram }} from {TOPBAR_JS.as_uri()!r};

const els = {{
  runtime: {{ textContent: "" }},
  activeRequests: {{ textContent: "" }},
  gpu0Text: {{ textContent: "" }},
  gpu0Bar: {{ style: {{ width: "0%" }} }},
  gpu1Text: {{ textContent: "" }},
  gpu1Bar: {{ style: {{ width: "0%" }} }},
}};

const tb = new TopbarController(els, {{ throttleMs: 1000 }});
const ok1 = tb.applyTelemetry({{
  runtime_state: "GENERATING",
  gpu0: {{ used_mb: 2048, total_mb: 8192 }},
  gpu1: {{ used_mb: 1024, total_mb: 8192 }},
  active_requests: 3,
}}, 1000);
if (!ok1) throw new Error("Expected first telemetry update to apply");
if (els.runtime.textContent !== "GENERATING") throw new Error("Runtime mismatch");
if (els.activeRequests.textContent !== "3") throw new Error("Active requests mismatch");
if (els.gpu0Bar.style.width !== "25%") throw new Error("GPU0 bar mismatch");

// Throttled within 1Hz window
const ok2 = tb.applyTelemetry({{ active_requests: 9 }}, 1500);
if (ok2) throw new Error("Expected 1Hz throttle to skip update at +500ms");

// Applied after 1Hz window
const ok3 = tb.applyTelemetry({{ active_requests: 4 }}, 2000);
if (!ok3 || els.activeRequests.textContent !== "4") throw new Error("Expected update at +1000ms");

console.log("ATLAS-252 PASS: TopbarController 1Hz SSE gauge updates verified.");
"""
    r = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True)
    print(r.stdout)
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        return r.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
