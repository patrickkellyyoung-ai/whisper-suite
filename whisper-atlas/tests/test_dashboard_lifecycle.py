"""Executable test for ATLAS-261 (dashboard/js/lifecycle.js)."""

import http.server
import json
import subprocess
import sys
import threading


class _LifecycleHandler(http.server.BaseHTTPRequestHandler):
    state = {"vram_used_mb": 2048, "vram_total_mb": 8192, "backend": "native-cuda"}

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/v1/models/load":
            self.state["vram_used_mb"] = 2048
        elif self.path == "/v1/models/unload":
            self.state["vram_used_mb"] = 256
        elif self.path == "/v1/models/evict":
            self.state["vram_used_mb"] = 128
        elif self.path == "/v1/models/switch-backend":
            self.state["backend"] = body.get("backend", "cpu-native")
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(
            json.dumps(
                {
                    "ok": True,
                    "backend": self.state["backend"],
                    "gpus": [{"used_mb": self.state["vram_used_mb"], "total_mb": self.state["vram_total_mb"]}],
                }
            ).encode("utf-8")
        )

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> int:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _LifecycleHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        node_script = f"""
import {{ loadModel, unloadModel, evictIdleModels, switchBackend, computeVramGauge, renderLifecyclePanelHTML }} from "file:///C:/Users/Kelly/Desktop/Projects/whisper_atlas/dashboard/js/lifecycle.js";
import assert from "node:assert/strict";

const base = "http://127.0.0.1:{port}";
const loaded = await loadModel(base, "qwen2-0.5b", "native-cuda");
const gBefore = computeVramGauge(loaded.gpus);
assert.equal(gBefore.usedMb, 2048);

const switched = await switchBackend(base, "qwen2-0.5b", "cpu-native");
assert.equal(switched.backend, "cpu-native");

const unloaded = await unloadModel(base, "qwen2-0.5b");
const gAfter = computeVramGauge(unloaded.gpus);
assert.ok(gAfter.usedMb < gBefore.usedMb, "Unloading must drop VRAM gauge");

const html = renderLifecyclePanelHTML([{{ id: "qwen2-0.5b", backend: "cpu-native" }}], unloaded.gpus);
assert.ok(html.includes("Evict Idle"));
assert.ok(html.includes("256 / 8192 MB"));

await evictIdleModels(base);
console.log("ATLAS-261 PASS: lifecycle.js load/unload/evict/switchBackend verified and VRAM drops");
"""
        res = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            capture_output=True,
            text=True,
        )
        sys.stdout.write(res.stdout)
        sys.stderr.write(res.stderr)
        return res.returncode
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
