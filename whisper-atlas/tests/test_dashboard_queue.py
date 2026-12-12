"""ATLAS-262: Smoke test for dashboard/js/queue.js."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE_JS = ROOT / "dashboard" / "js" / "queue.js"


def main() -> int:
    assert QUEUE_JS.exists(), f"Missing {QUEUE_JS}"
    node_script = f"""
import {{ QueueMonitorController }} from {QUEUE_JS.as_uri()!r};

const cancelled = [];
const mockFetch = async (url, opts) => {{
  cancelled.push(url);
  return {{ ok: true, status: 200, json: async () => ({{ cancelled: true, url }}) }};
}};

const q = new QueueMonitorController({{ fetchImpl: mockFetch }});
q.setRequests([
  {{ id: "req-1", status: "ACTIVE", tokens: 12 }},
  {{ id: "req-2", status: "QUEUED", tokens: 0 }},
  {{ id: "req-3", status: "ACTIVE", tokens: 40 }},
]);

await q.cancelRequest("req-2");
if (cancelled.length !== 1 || !cancelled[0].includes("req-2")) {{
  throw new Error("Expected only req-2 to be cancelled");
}}
const remainingIds = q.requests.map((r) => r.id);
if (JSON.stringify(remainingIds) !== JSON.stringify(["req-1", "req-3"])) {{
  throw new Error("Unexpected remaining requests: " + JSON.stringify(remainingIds));
}}

console.log("ATLAS-262 PASS: QueueMonitorController cancelled only target request req-2.");
"""
    r = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True)
    print(r.stdout)
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        return r.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
