"""Tests for APEX-147 (ui/js/mcp_setup.js)."""

import subprocess
import sys

NODE_SCRIPT = r"""
import { validateMcpConfig, renderMcpSetupHTML } from "file:///C:/Users/Kelly/Desktop/Projects/whisper_apex/ui/js/mcp_setup.js";
import assert from "node:assert/strict";

assert.equal(validateMcpConfig({ name: "atlas", transport: "stdio", command: "python -m atlas.mcp" }).valid, true);
assert.equal(validateMcpConfig({ name: "remote", transport: "http", url: "http://127.0.0.1:8080/mcp" }).valid, true);
assert.equal(validateMcpConfig({ name: "", transport: "stdio", command: "x" }).valid, false);
assert.equal(validateMcpConfig({ name: "bad", transport: "http" }).valid, false);

const html = renderMcpSetupHTML([{ name: "atlas", transport: "stdio", enabled: true }]);
assert.ok(html.includes("MCP Servers (1)"));
assert.ok(html.includes("atlas"));
console.log("APEX-147 PASS: mcp_setup.js validation and HTML rendering verified");
"""


def test_mcp_setup_ui() -> None:
    res = subprocess.run(
        ["node", "--input-type=module", "-e", NODE_SCRIPT],
        capture_output=True,
        text=True,
    )
    sys.stdout.write(res.stdout)
    sys.stderr.write(res.stderr)
    assert res.returncode == 0


if __name__ == "__main__":
    test_mcp_setup_ui()
