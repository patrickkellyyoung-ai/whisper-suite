from pathlib import Path
import shutil
import subprocess


def test_apex_connector():
    js_path = Path(__file__).resolve().parent.parent / "ide" / "js" / "apex_bridge.js"
    assert js_path.exists(), f"Missing {js_path}"
    content = js_path.read_text(encoding="utf-8")
    assert "class ApexConnector" in content

    node = shutil.which("node")
    if node:
        script = f"""
const {{ ApexConnector }} = require({str(js_path)!r});
(async () => {{
  const offlineConn = new ApexConnector({{
    fetchImpl: async () => {{ throw new Error("ECONNREFUSED"); }}
  }});
  const p1 = await offlineConn.ping();
  if (p1.online !== false) throw new Error("expected offline");
  const ev1 = await offlineConn.submitEvent("build", {{ ok: true }});
  if (!ev1.offline || ev1.sent) throw new Error("expected graceful offline");

  const onlineConn = new ApexConnector({{
    fetchImpl: async () => ({{ ok: true, status: 200 }})
  }});
  const p2 = await onlineConn.ping();
  if (!p2.online) throw new Error("expected online");
  const ev2 = await onlineConn.submitEvent("build", {{ ok: true }});
  if (!ev2.sent || ev2.offline) throw new Error("expected sent");
  console.log("NODE_OK");
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "NODE_OK" in proc.stdout


if __name__ == "__main__":
    test_apex_connector()
    print("WHISP-137_PASS")
