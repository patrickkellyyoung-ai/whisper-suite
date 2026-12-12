"""ATLAS-257: Smoke test for dashboard/js/profiles.js."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROFILES_JS = ROOT / "dashboard" / "js" / "profiles.js"


def main() -> int:
    assert PROFILES_JS.exists(), f"Missing {PROFILES_JS}"
    node_script = f"""
import {{ ProfileEditorController, previewDual3050Placement }} from {PROFILES_JS.as_uri()!r};

const p = previewDual3050Placement(32, 24, 128);
if (p.gpu0Layers !== 12 || p.gpu1Layers !== 12 || p.cpuLayers !== 8) {{
  throw new Error("Unexpected dual-3050 placement: " + JSON.stringify(p));
}}

const saved = [];
const mockFetch = async (url, opts) => {{
  const body = JSON.parse(opts.body);
  saved.push({{ url, body }});
  return {{ ok: true, status: 200, json: async () => ({{ saved: true, profile: body }}) }};
}};

const editor = new ProfileEditorController({{ fetchImpl: mockFetch }});
const res = await editor.saveProfile("mdl_1", {{
  name: "fast-q4",
  device: "dual-3050",
  gpu_layers: 24,
  context_length: 8192,
  quant: "Q4_0",
}});
if (!res.saved || saved.length !== 1) throw new Error("Profile save failed");
console.log("ATLAS-257 PASS: ProfileEditorController dual-3050 placement & save verified.");
"""
    r = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True)
    print(r.stdout)
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        return r.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
