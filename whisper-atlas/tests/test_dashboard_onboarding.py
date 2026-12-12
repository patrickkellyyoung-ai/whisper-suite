"""ATLAS-263: Smoke test for dashboard/js/onboarding.js."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ONBOARD_JS = ROOT / "dashboard" / "js" / "onboarding.js"


def main() -> int:
    assert ONBOARD_JS.exists(), f"Missing {ONBOARD_JS}"
    node_script = f"""
import {{ OnboardingWizard }} from {ONBOARD_JS.as_uri()!r};

const mockFetch = async (url, opts) => {{
  if (url === "/api/hardware/gpus") {{
    return {{ ok: true, status: 200, json: async () => ({{ gpus: [{{ id: 0, name: "RTX 3050" }}, {{ id: 1, name: "RTX 3050" }}] }}) }};
  }}
  if (url === "/api/models/discover") {{
    return {{ ok: true, status: 200, json: async () => ({{ discovered: [{{ path: "C:/models/tiny.gguf", bytes: 1024 }}] }}) }};
  }}
  if (url === "/api/models/register") {{
    const body = JSON.parse(opts.body);
    return {{ ok: true, status: 200, json: async () => ({{ registered: {{ model_id: "mdl_onboard", canonical_path: body.path, bytes_copied: 0 }} }}) }};
  }}
  if (url === "/v1/chat/completions") {{
    return {{ ok: true, status: 200, json: async () => ({{ choices: [{{ message: {{ content: "Ready!" }} }}] }}) }};
  }}
  return {{ ok: false, status: 404 }};
}};

const wiz = new OnboardingWizard({{ fetchImpl: mockFetch }});
const gpus = await wiz.detectGpus();
if (gpus.length !== 2) throw new Error("Expected 2 GPUs");
const mdl = await wiz.selectAndRegisterFolder("C:/models");
if (mdl.bytes_copied !== 0) throw new Error("Expected 0 bytes copied");
const out = await wiz.runFirstInference("Hi");
if (wiz.step !== 4 || !out.choices[0].message.content) throw new Error("Onboarding incomplete");

console.log("ATLAS-263 PASS: OnboardingWizard 3-step flow completed with 0 bytes copied.");
"""
    r = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True)
    print(r.stdout)
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        return r.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
