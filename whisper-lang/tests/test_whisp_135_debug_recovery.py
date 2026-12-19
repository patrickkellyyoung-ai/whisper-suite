from pathlib import Path
import shutil
import subprocess


def test_debug_recovery():
    js_path = Path(__file__).resolve().parent.parent / "ide" / "js" / "debug_recovery.js"
    assert js_path.exists(), f"Missing {js_path}"
    content = js_path.read_text(encoding="utf-8")
    assert "class DebugRecoveryManager" in content
    assert "handleTermination" in content

    node = shutil.which("node")
    if node:
        script = f"""
const {{ DebugRecoveryManager }} = require({str(js_path)!r});
(async () => {{
  const mgr = new DebugRecoveryManager({{ maxRestarts: 2 }});
  const r1 = await mgr.handleTermination(139, "SIGSEGV", async () => {{}});
  if (!r1.recovered || r1.attempt !== 1) throw new Error("expected recovery 1");
  const r2 = await mgr.handleTermination(1, null, async () => {{}});
  if (!r2.recovered || r2.attempt !== 2) throw new Error("expected recovery 2");
  const r3 = await mgr.handleTermination(1, null, async () => {{}});
  if (r3.recovered || r3.reason !== "max_restarts_exceeded") throw new Error("expected max_restarts_exceeded");
  mgr.reset();
  if (mgr.state !== "idle" || mgr.restartCount !== 0) throw new Error("reset failed");
  console.log("NODE_OK");
}})().catch((e) => {{ console.error(e); process.exit(1); }});
"""
        proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True)
        assert "NODE_OK" in proc.stdout


if __name__ == "__main__":
    test_debug_recovery()
    print("WHISP-135_PASS")
