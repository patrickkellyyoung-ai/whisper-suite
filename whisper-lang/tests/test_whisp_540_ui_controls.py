"""WHISP-540 acceptance: ui controls render safely (Python) and bind live (JS)."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ui.controls import (  # noqa: E402
    UiError, button, controls_js, dropdown, text_input, textarea, toggle,
    with_controls,
)

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not on PATH")

FAKE_DOM = r"""
class FakeEl {
  constructor(tag) {
    this.tagName = tag.toUpperCase(); this.children = []; this.attrs = {};
    this.className = ""; this._text = ""; this.listeners = {};
    this.value = ""; this.checked = false;
  }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map(c => c.textContent).join(""); }
  appendChild(c) { this.children.push(c); return c; }
  setAttribute(k, v) { this.attrs[k] = String(v); if (k === "value") this.value = String(v); }
  getAttribute(k) { return this.attrs[k]; }
  addEventListener(t, f) { (this.listeners[t] ||= []).push(f); }
  removeEventListener(t, f) { this.listeners[t] = (this.listeners[t] || []).filter(x => x !== f); }
  dispatch(t) { (this.listeners[t] || []).forEach(f => f({ type: t })); }
}
class FakeText { constructor(t) { this._text = String(t); } get textContent() { return this._text; } }
globalThis.document = {
  createElement: (t) => new FakeEl(t),
  createTextNode: (t) => new FakeText(t),
};
"""

JS_SCRIPT = r"""
const assert = require("node:assert");

// button fires its handler, label via text nodes only.
let clicks = 0;
const btn = WhisperUI.button("Press <b>me</b>", () => clicks++);
assert.strictEqual(btn.tagName, "BUTTON");
assert.strictEqual(btn.textContent, "Press <b>me</b>");
btn.dispatch("click");
assert.strictEqual(clicks, 1);

// text_input two-way signal binding.
const name = signal("ada");
const input = WhisperUI.text_input({ signal: name, placeholder: "name" });
assert.strictEqual(input.value, "ada");
input.value = "grace";
input.dispatch("input");
assert.strictEqual(name.get(), "grace");
name.set("edsger");
assert.strictEqual(input.value, "edsger");

// textarea binding.
const bio = signal("hi");
const area = WhisperUI.textarea({ signal: bio, rows: 3 });
assert.strictEqual(area.value, "hi");
area.value = "longer bio";
area.dispatch("input");
assert.strictEqual(bio.get(), "longer bio");

// toggle binding.
const onFlag = signal(false);
const tgl = WhisperUI.toggle({ signal: onFlag, label: "Enabled" });
const box = tgl.children[0];
assert.strictEqual(box.checked, false);
box.checked = true;
box.dispatch("change");
assert.strictEqual(onFlag.get(), true);
onFlag.set(false);
assert.strictEqual(box.checked, false);
assert.ok(tgl.textContent.includes("Enabled"));

// dropdown binding + validation.
const choice = signal("b");
const dd = WhisperUI.dropdown({
  signal: choice,
  options: [{ value: "a", label: "Alpha" }, { value: "b", label: "Beta" }],
});
assert.strictEqual(dd.children.length, 2);
assert.strictEqual(dd.children[1].textContent, "Beta");
assert.strictEqual(dd.value, "b");
dd.value = "a";
dd.dispatch("change");
assert.strictEqual(choice.get(), "a");
assert.throws(() => WhisperUI.dropdown({ options: [] }), /at least one option/);

console.log("CONTROLS OK");
"""


def test_python_builders_render_and_escape():
    assert ">Go&lt;now&gt;</button>" in button("Go<now>", control_id="b1")
    assert 'onclick="go()"' in button("Go", on_click="go()")
    field = text_input(control_id="name", label="Your <name>", value='a"b',
                       placeholder="type")
    assert 'value="a&quot;b"' in field and "Your &lt;name&gt;" in field
    area = textarea(control_id="bio", value="<b>x</b>", rows=3)
    assert "&lt;b&gt;x&lt;/b&gt;" in area and 'rows="3"' in area
    assert " checked" in toggle(control_id="t", label="On", checked=True)
    assert " checked" not in toggle(control_id="t", label="On")
    dd = dropdown([{"value": "a", "label": "Alpha"}, "b"],
                  control_id="sel", value="b", label="Pick")
    assert '<option value="a">Alpha</option>' in dd
    assert '<option value="b" selected>b</option>' in dd


def test_python_builders_validation():
    with pytest.raises(UiError):
        dropdown([])
    with pytest.raises(UiError):
        dropdown(["a"], value="missing")
    with pytest.raises(UiError):
        textarea(rows=0)
    with pytest.raises(UiError):
        button("x", control_id="")


@needs_node
def test_js_controls_bind_live(tmp_path):
    source = FAKE_DOM + with_controls("console.log('controls loaded');\n")
    target = tmp_path / "controls.js"
    target.write_text(source + JS_SCRIPT, encoding="utf-8")
    proc = subprocess.run([NODE, str(target)], capture_output=True, text=True,
                          timeout=60, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr
    assert "CONTROLS OK" in proc.stdout


def test_with_controls_idempotent():
    once = with_controls("console.log(1);\n")
    assert "__WHISPER_REACTIVE_RUNTIME__" in once
    assert "__WHISPER_UI_CONTROLS__" in once
    assert with_controls(once) == once
    assert controls_js().startswith("// __WHISPER_UI_CONTROLS__")
    with pytest.raises(UiError):
        with_controls(42)  # type: ignore[arg-type]


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: HTML builders escaped; JS controls bind two-ways under node")
        print("WHISP-540 PASS: input controls (`ui.button`, `ui.text_input`, `ui.textarea`, `ui.toggle`, `ui.dropdown`)")
    raise SystemExit(rc)
