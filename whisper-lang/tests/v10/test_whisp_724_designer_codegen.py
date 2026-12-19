"""WHISP-724 acceptance: bi-directional visual canvas <-> .wh codegen.

Runs ide/js/designer_codegen.js under Node: model -> generated .wh,
generated .wh -> model (round-trip equality), DesignerSync events,
and syntax-error behavior.

Run: python tests/v10/test_whisp_724_designer_codegen.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
JS = ROOT / "ide" / "js" / "designer_codegen.js"

DRIVER = r"""
const assert = require("assert");
const dc = require(process.argv[2]);
const { createNode, generate, parseWhisper, validateModel, DesignerSync } = dc;

function eq(a, b, msg) {
  assert.deepStrictEqual(a, b, msg);
}

// --- generate: formatted, clean .wh ---------------------------------
const model = createNode("col", { gap: 8 }, [
  createNode("text", { text: "Hello \"World\"" }),
  createNode("row", { gap: 4, align: "center" }, [
    createNode("button", { label: "OK", onClick: "onOk" }),
    createNode("input", { name: "email", placeholder: "you@x.io" }),
  ]),
  createNode("card", { title: "Info", elevation: 2 }, [
    createNode("markdown", { text: "# Hi\n\n- item" }),
  ]),
]);
const code = generate(model, { title: "My App" });
assert.ok(code.startsWith("import std.ui\n"), code);
assert.ok(code.includes('ui.window("My App", fn() {'), code);
assert.ok(code.includes("ui.col([") && code.includes("gap=8"), code);
assert.ok(code.includes('ui.button("OK", on_click="onOk")'), code);
assert.ok(code.includes('ui.text_input("email", placeholder="you@x.io")'), code);
assert.ok(code.includes("elevation=2"), code);
assert.ok(code.includes('Hello \\"World\\"'), "quotes escaped: " + code);

// --- round-trip: code -> model deep-equals the original -------------
const parsed = parseWhisper(code);
assert.strictEqual(parsed.title, "My App");
eq(parsed.model, model, "round-trip model mismatch:\n" + JSON.stringify(parsed.model, null, 2));

// --- generate is idempotent through parse ---------------------------
eq(generate(parsed.model, { title: parsed.title }), code, "regeneration unstable");

// --- parse hand-written gui-style code ------------------------------
const hand = [
  "import std.ui",
  "",
  "fn main() -> i64 {",
  '    ui.window("Hand", fn() {',
  "        return ui.row([",
  '            ui.text("left"),',
  '            ui.split([ui.text("a"), ui.text("b")], ratio=[2, 1]),',
  "        ], gap=12)",
  "    })",
  "    return 0",
  "}",
].join("\n");
const handParsed = parseWhisper(hand);
assert.strictEqual(handParsed.title, "Hand");
assert.strictEqual(handParsed.model.type, "row");
assert.strictEqual(handParsed.model.props.gap, 12);
assert.strictEqual(handParsed.model.children[1].type, "split");
assert.deepStrictEqual(handParsed.model.children[1].props.ratio, [2, 1]);

// --- grid / textarea / empty container round-trip -------------------
const m2 = createNode("grid", { columns: 3 }, [
  createNode("textarea", { name: "bio", rows: 4 }),
  createNode("col", {}, []),
]);
eq(parseWhisper(generate(m2, { title: "G" })).model, m2, "grid roundtrip");
const empty = createNode("col", {}, []);
eq(parseWhisper(generate(empty, { title: "E" })).model, empty, "empty container roundtrip");

// --- DesignerSync bidirectional events ------------------------------
const sync = new DesignerSync(model, { title: "My App" });
assert.strictEqual(sync.getCode(), code);
const events = [];
const off = sync.onChange((e) => events.push(e.source));
const model2 = createNode("text", { text: "replaced" });
const code2 = sync.setModel(model2);
assert.ok(code2.includes('ui.text("replaced")'));
eq(sync.getModel(), model2);
const back = sync.setCode(code);
eq(back, model, "setCode should restore original model");
assert.deepStrictEqual(events, ["model", "code"], events);
off();
sync.setModel(model2);
assert.deepStrictEqual(events, ["model", "code"], "unsubscribed listener fired");

// --- bad code throws with location and leaves state untouched -------
let threw = false;
try {
  sync.setCode('ui.window("T", fn() { return ui.col([ui.text("unterminated) }) })');
} catch (e) {
  threw = true;
  assert.ok(e.line >= 1 && e.col >= 1, "error carries line/col: " + e.message);
}
assert.ok(threw, "bad code must throw");
eq(sync.getModel(), model2, "model mutated by failed setCode");

// --- validation ------------------------------------------------------
assert.throws(() => createNode("nosuchtype"), /Unknown canvas node type/);
assert.throws(() => validateModel(createNode("split", {}, [createNode("text", { text: "x" })])),
              /exactly 2 children/);
assert.throws(() => generate({ type: "bogus", props: {}, children: [] }), /Invalid canvas node/);

console.log("WHISP724_DESIGNER_CODEGEN_OK (JS side)");
"""

def main() -> int:
    assert JS.is_file(), f"missing deliverable {JS}"
    assert JS.stat().st_size > 3000, "designer_codegen.js suspiciously small"
    with tempfile.TemporaryDirectory() as td:
        driver = Path(td) / "driver.cjs"
        # node 26 treats .js as ESM only if package says so; .cjs forces CJS
        driver.write_text(DRIVER, encoding="utf-8")
        proc = subprocess.run(
            ["node", str(driver), str(JS).replace("\\", "/")],
            cwd=ROOT, capture_output=True, text=True, timeout=120)
        out = (proc.stdout or "") + (proc.stderr or "")
        print(out.strip()[-1500:])
        assert proc.returncode == 0, f"node driver failed rc={proc.returncode}"
        assert "WHISP724_DESIGNER_CODEGEN_OK" in out
    print("WHISP-724 PASS: designer codegen round-trips canvas <-> .wh")
    print("WHISP724_DESIGNER_CODEGEN_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
