"""WHISP-725 acceptance: visual event wiring (double-click -> handler).

Run: python tests/v10/test_whisp_725_event_wiring.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JS = ROOT / "ide" / "js" / "event_wiring.js"
GEN = ROOT / "ide" / "js" / "designer_codegen.js"

DRIVER = r"""
const assert = require("assert");
const ew = require(process.argv[2]);
const dc = require(process.argv[3]);
const { createNode } = dc;

const model = createNode("col", { gap: 8 }, [
  createNode("button", { label: "Save", onClick: "onSave" }),
  createNode("input", { name: "email", onChange: "emailChanged" }),
  createNode("text", { text: "plain" }),
  createNode("button", { label: "Cancel" }),
]);

// collectHandlers finds both explicit wirings with paths
const handlers = ew.collectHandlers(model);
assert.deepStrictEqual(
  handlers.map(h => [h.event, h.handler, h.path.join("/")]),
  [["click", "onSave", "0"], ["change", "emailChanged", "1"]],
  JSON.stringify(handlers));

// double-click the wired button: jumps to existing handler, code untouched
const existing = [
  "import std.ui", "",
  "fn main() -> i64 {", "    return 0", "}", "",
  "fn onSave() {", '    print("saved")', "}", "",
].join("\n");
const jump = ew.doubleClick(model, [0], { code: existing });
assert.strictEqual(jump.created, false);
assert.strictEqual(jump.handlerName, "onSave");
assert.strictEqual(jump.code, existing);
assert.deepStrictEqual([jump.location.line, jump.location.col], [7, 1], JSON.stringify(jump.location));

// double-click the unwired Cancel button (path form + identity form):
// generates a convention-named stub and jumps to it
const gen1 = ew.doubleClick(model, [3], { code: existing });
assert.strictEqual(gen1.created, true);
assert.strictEqual(gen1.handlerName, "button_click");
assert.ok(gen1.code.includes("fn button_click() {"), gen1.code);
assert.ok(gen1.code.includes("wire me: button click handler"), gen1.code);
assert.strictEqual(gen1.location.name, "button_click");
assert.ok(gen1.code.split("\n")[gen1.location.line - 1].includes("fn button_click()"));

// second double-click on the now-wired path jumps to the same stub
// NOTE: model itself is unchanged (handler was generated in code, not wired)
const gen2 = ew.doubleClick(model, [3], { code: gen1.code });
assert.strictEqual(gen2.created, false);
assert.strictEqual(gen2.location.line, gen1.location.line);

// node-identity target (not just paths)
const textNode = model.children[2];
const gen3 = ew.doubleClick(model, textNode, { code: "", event: "click" });
assert.strictEqual(gen3.handlerName, "text_click");
assert.deepStrictEqual(gen3.path, [2]);

// setHandler wires a name into a clone; original model untouched
const wired = ew.setHandler(model, [3], "click", "onCancel");
assert.strictEqual(model.children[3].props.onClick, undefined);
assert.strictEqual(wired.children[3].props.onClick, "onCancel");

// generateMissingHandlers appends stubs for every wired handler missing
const filled = ew.generateMissingHandlers(model, existing);
assert.deepStrictEqual(filled.created, ["emailChanged"], filled.created);
assert.ok(filled.code.includes("fn emailChanged() {"));
assert.ok(filled.code.includes("fn onSave()"), "existing handler kept once");
assert.strictEqual(filled.code.split("fn onSave").length - 1, 1);

// regenerated .wh from the wired model round-trips handler props
const round = dc.parseWhisper(dc.generate(wired, { title: "Wired" }));
assert.strictEqual(round.model.children[3].props.onClick, "onCancel");
assert.strictEqual(round.model.children[1].props.onChange, "emailChanged");

// sanitization + location/name helpers
assert.strictEqual(ew.sanitizeIdent("my handler!"), "my_handler");
assert.strictEqual(ew.sanitizeIdent("9lives"), "h_9lives");
assert.strictEqual(ew.sanitizeIdent(""), "handler");
assert.ok(ew.existingHandlerNames(existing).has("onSave"));
assert.strictEqual(ew.findHandlerLocation(existing, "missingFn"), null);

// errors: bad path, foreign node, unsupported event
assert.throws(() => ew.doubleClick(model, [99], {}), /no canvas node/);
assert.throws(() => ew.doubleClick(model, createNode("text", { text: "x" }), {}), /not part of/);
assert.throws(() => ew.doubleClick(model, [0], { event: "hover" }), /unsupported event/);
assert.throws(() => ew.setHandler(model, [42], "click", "x"), /no canvas node/);

console.log("WHISP725_EVENT_WIRING_OK (JS side)");
"""


def main() -> int:
    assert JS.is_file(), f"missing deliverable {JS}"
    assert GEN.is_file(), f"missing designer_codegen {GEN}"
    with tempfile.TemporaryDirectory() as td:
        driver = Path(td) / "driver725.cjs"
        driver.write_text(DRIVER, encoding="utf-8")
        proc = subprocess.run(
            ["node", str(driver), str(JS).replace("\\", "/"), str(GEN).replace("\\", "/")],
            cwd=ROOT, capture_output=True, text=True, timeout=120)
        out = (proc.stdout or "") + (proc.stderr or "")
        print(out.strip()[-1500:])
        assert proc.returncode == 0, f"node driver failed rc={proc.returncode}"
        assert "WHISP725_EVENT_WIRING_OK" in out
    print("WHISP-725 PASS: event wiring double-click -> handler generation + jump")
    print("WHISP725_EVENT_WIRING_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
