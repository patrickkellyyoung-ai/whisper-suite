"""Executable test for ATLAS-264 (dashboard/js/nocopy_widget.js)."""

import http.server
import json
import subprocess
import sys
import threading


class _DiagHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/api/diagnostics":
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(
            json.dumps(
                {
                    "registered_model_bytes": 16 * (1024 ** 3),
                    "atlas_disk_bytes": 12 * (1024 ** 2),
                }
            ).encode("utf-8")
        )

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> int:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _DiagHandler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        node_script = f"""
import {{ fetchNoCopyStats, renderNoCopyWidgetHTML }} from "file:///C:/Users/Kelly/Desktop/Projects/whisper_atlas/dashboard/js/nocopy_widget.js";
import assert from "node:assert/strict";

const stats = await fetchNoCopyStats("http://127.0.0.1:{port}");
assert.equal(stats.registeredGb, 16);
assert.equal(stats.atlasDiskMb, 12);
assert.equal(stats.zeroDuplication, true);

const html = renderNoCopyWidgetHTML(stats);
assert.ok(html.includes("16 GB"));
assert.ok(html.includes("12 MB"));
assert.ok(html.includes("ZERO DUPLICATION VERIFIED"));
console.log("ATLAS-264 PASS: nocopy_widget.js read /api/diagnostics and verified <50MB disk usage");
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
