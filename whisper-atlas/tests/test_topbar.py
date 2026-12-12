"""Executable test for ATLAS-272 (dashboard/js/topbar.js)."""

import subprocess
import sys

NODE_SCRIPT = r"""
import { formatOfflineBanner, createErrorToast, checkBackendHealth, renderTopbarHTML } from "file:///C:/Users/Kelly/Desktop/Projects/whisper_atlas/dashboard/js/topbar.js";
import assert from "node:assert/strict";

const health = await checkBackendHealth("http://127.0.0.1:1");
assert.equal(health.online, false);
assert.equal(health.banner.visible, true);
assert.ok(health.banner.message.startsWith("OFFLINE:"));

const toast = createErrorToast(new Error("Preflight failed: missing shard"), "Model Load");
assert.equal(toast.level, "error");
assert.ok(toast.detail.includes("missing shard"));

const html = renderTopbarHTML({ online: false, banner: health.banner, toasts: [toast] });
assert.ok(html.includes("offline-banner"));
assert.ok(html.includes("error-toast"));
console.log("ATLAS-272 PASS: topbar.js surfaces honest offline banner and error toasts");
"""


def main() -> int:
    res = subprocess.run(
        ["node", "--input-type=module", "-e", NODE_SCRIPT],
        capture_output=True,
        text=True,
    )
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
