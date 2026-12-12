"""ATLAS-254: Smoke test for dashboard/js/discover.js."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DISCOVER_JS = ROOT / "dashboard" / "js" / "discover.js"


def main() -> int:
    assert DISCOVER_JS.exists(), f"Missing {DISCOVER_JS}"
    node_script = f"""
import {{ DiscoverModalController }} from {DISCOVER_JS.as_uri()!r};

let bytesCopied = 0;
const mockFetch = async (url, opts) => {{
  const body = JSON.parse(opts.body);
  if (url === "/api/models/discover") {{
    return {{
      ok: true,
      status: 200,
      json: async () => ({{
        discovered: [{{ path: body.root_dir + "/tiny.gguf", name: "tiny.gguf", bytes: 1024 }}],
        count: 1,
      }}),
    }};
  }}
  if (url === "/api/models/register") {{
    return {{
      ok: true,
      status: 200,
      json: async () => ({{
        registered: {{ model_id: "mdl_123", canonical_path: body.path, bytes_copied: bytesCopied }},
      }}),
    }};
  }}
  return {{ ok: false, status: 404 }};
}};

const ctrl = new DiscoverModalController({{ fetchImpl: mockFetch }});
const found = await ctrl.scanDirectory("C:/models");
if (found.length !== 1) throw new Error("Expected 1 discovered model");
ctrl.toggleSelect(found[0].path);
const reg = await ctrl.registerSelected();
if (reg.length !== 1 || reg[0].bytes_copied !== 0) {{
  throw new Error("Expected 1 registered model with 0 bytes copied");
}}
console.log("ATLAS-254 PASS: DiscoverModalController scanned and registered with 0 bytes copied.");
"""
    r = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True)
    print(r.stdout)
    if r.returncode != 0:
        print(r.stderr, file=sys.stderr)
        return r.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
