from pathlib import Path
import shutil
import subprocess


def test_apex_offline_graceful_degradation():
    js_path = Path(__file__).resolve().parent.parent.parent / "ide" / "js" / "apex_bridge.js"
    assert js_path.exists(), f"Missing {js_path}"

    node = shutil.which("node")
    if node:
        script = f"""
const {{ ApexConnector }} = require({str(js_path)!r});
(async () => {{
  const noFetch = new ApexConnector({{ fetchImpl: null }});
  const p0 = await noFetch.ping();
  if (p0.online !== false) throw new Error("expected offline without fetch");
  const e0 = await noFetch.submitEvent("compile", {{ ok: true }});
  if (!e0.offline || e0.sent) throw new Error("expected graceful offline without fetch");

  const refused = new ApexConnector({{
    fetchImpl: async () => {{ throw new Error("ECONNREFUSED"); }}
  }});
  const p1 = await refused.ping();
  if (p1.online !== false || p1.reason !== "ECONNREFUSED") throw new Error("expected ECONNREFUSED reason");
  const e1 = await refused.submitEvent("compile", {{ ok: true }});
  if (!e1.offline || e1.sent) throw new Error("expected graceful offline on connection refused");
  console.log("NODE_OK");
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "NODE_OK" in proc.stdout


if __name__ == "__main__":
    test_apex_offline_graceful_degradation()
    print("WHISP-163_PASS")
