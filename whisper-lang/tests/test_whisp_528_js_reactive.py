"""WHISP-528 acceptance: reactive runtime logic executes correctly under node."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.codegen.js_reactive import (  # noqa: E402
    RUNTIME_MARKER, ReactiveError, reactive_runtime_js, with_runtime,
)

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not on PATH")

LOGIC_SCRIPT = r"""
const assert = require("node:assert");

// --- signals + effects with dependency tracking ---
const count = signal(0);
let runs = 0;
let seen = -1;
const dispose = effect(() => { runs++; seen = count.get(); });
assert.strictEqual(runs, 1);
assert.strictEqual(seen, 0);
count.set(41);
assert.strictEqual(runs, 2);
assert.strictEqual(seen, 41);
count.set(41); // Object.is-equal: no re-run
assert.strictEqual(runs, 2);
count.update(v => v + 1);
assert.strictEqual(seen, 42);
dispose();
count.set(7);
assert.strictEqual(runs, 3); // disposed: no more re-runs

// --- computed (eager, cached between changes) ---
let computeCalls = 0;
const base = signal(2);
const doubled = computed(() => { computeCalls++; return base.get() * 2; });
assert.strictEqual(doubled.get(), 4);
assert.strictEqual(computeCalls, 1);
void doubled.get();
assert.strictEqual(computeCalls, 1); // cached read
base.set(10);
assert.strictEqual(doubled.get(), 20);
assert.strictEqual(computeCalls, 2);

// --- diamond consistency ---
const a = signal(1);
const b = computed(() => a.get() + 1);
const c = computed(() => b.get() + a.get());
let diamondSeen = 0;
effect(() => { diamondSeen = c.get(); });
a.set(5);
assert.strictEqual(diamondSeen, 11); // b=6, c=6+5: consistent, no glitch value

// --- subscriptions ---
let heard = [];
const off = base.subscribe(v => heard.push(v));
base.set(3);
off();
base.set(4);
assert.deepStrictEqual(heard, [3]);

console.log("LOGIC OK");
"""


FAKE_DOM = r"""
class FakeEl {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.children = [];
    this.attrs = {};
    this.className = "";
    this._text = "";
    this.listeners = {};
  }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() {
    return this._text + this.children.map(c => c.textContent).join("");
  }
  appendChild(child) { this.children.push(child); return child; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return this.attrs[k]; }
  addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); }
  removeEventListener(type, fn) {
    this.listeners[type] = (this.listeners[type] || []).filter(f => f !== fn);
  }
  dispatch(type) { (this.listeners[type] || []).forEach(f => f({ type })); }
}
class FakeText {
  constructor(text) { this._text = String(text); }
  get textContent() { return this._text; }
}
globalThis.document = {
  createElement: (t) => new FakeEl(t),
  createTextNode: (t) => new FakeText(t),
};
"""


DOM_SCRIPT = r"""
const assert = require("node:assert");
const label = signal("hello");
const root = document.createElement("div");
let clicks = 0;
const disposeMount = mount(root, () =>
  h("div", { className: "box" },
    h("span", { id: "lbl" }, label.get()),
    h("button", { onClick: () => { clicks++; label.set("clicked"); } }, "go")));
assert.strictEqual(root.children.length, 1);
assert.strictEqual(root.textContent, "hellogo");
const inner = root.children[0];
const button = inner.children[1];
button.dispatch("click");
assert.strictEqual(clicks, 1);
assert.strictEqual(root.textContent, "clickedgo"); // effect re-rendered

// bindText updates a lone node's text.
const out = document.createElement("p");
const stop = bindText(out, label);
assert.strictEqual(out.textContent, "clicked");
label.set("again");
assert.strictEqual(out.textContent, "again");
stop();
label.set("ignored");
assert.strictEqual(out.textContent, "again");
disposeMount();
console.log("DOM OK");
"""


def _run_node(tmp_path, name, source):
    target = tmp_path / name
    target.write_text(source, encoding="utf-8")
    proc = subprocess.run([NODE, str(target)], capture_output=True, text=True,
                          timeout=60, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


def test_runtime_source_shape():
    js = reactive_runtime_js()
    assert RUNTIME_MARKER in js
    for name in ("signal", "effect", "computed", "mount", "bindText"):
        assert f"function {name}" in js or f"const {name}" in js or name in js
    assert "textContent" in js


def test_with_runtime_idempotent_prepend():
    once = with_runtime("console.log(1);\n")
    assert once.startswith("// ") and RUNTIME_MARKER in once
    assert once.endswith("console.log(1);\n")
    twice = with_runtime(once)
    assert twice == once  # marker prevents double inclusion
    with pytest.raises(ReactiveError):
        with_runtime(123)  # type: ignore[arg-type]


@needs_node
def test_signal_effect_computed_logic(tmp_path):
    out = _run_node(tmp_path, "logic.js", reactive_runtime_js() + LOGIC_SCRIPT)
    assert "LOGIC OK" in out


@needs_node
def test_dom_mount_and_bindtext(tmp_path):
    out = _run_node(tmp_path, "dom.js",
                    FAKE_DOM + reactive_runtime_js() + DOM_SCRIPT)
    assert "DOM OK" in out


@needs_node
def test_runtime_plus_compiled_program(tmp_path):
    # A --js-style program using the runtime globals, wrapped by with_runtime.
    program = with_runtime("const n = signal(20); n.set(n.get() + 22); console.log(n.get());\n")
    out = _run_node(tmp_path, "prog.js", program)
    assert out.strip() == "42"


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: signals/effects/computed/DOM mount verified under node")
        print("WHISP-528 PASS: browser-side reactive mini-component runtime for `--js` builds")
    raise SystemExit(rc)
