"""WHISP-535 browser JavaScript and userscript release-gate QA.

Checks generated code with Node's JavaScript parser/runtime and exercises the
Whisper DOM model. Direct execution prints the sealed-runner pass token.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.dom_css import emit_inject_css_js, emit_remove_css_js  # noqa: E402
from whisper_lang.stdlib.dom_lib import Document  # noqa: E402
from whisper_lang.stdlib.dom_observer import emit_on_appear_js  # noqa: E402
from whisper_lang.stdlib.dom_panel import emit_panel_js  # noqa: E402
from whisper_lang.tools.userscript import UserscriptMetadata, package_userscript  # noqa: E402


def test_generated_browser_helpers_parse_as_javascript():
    node = shutil.which("node")
    assert node, "Node.js is required for the JavaScript syntax release gate"
    snippets = [
        emit_panel_js("QA", [{"type": "text", "value": "safe"}]),
        emit_inject_css_js("#app { color: rgb(4, 5, 6); }"),
        emit_remove_css_js(),
        emit_on_appear_js(".late", "onLate"),
    ]
    for source in snippets:
        parsed = subprocess.run([node, "--check", "--input-type=commonjs"],
                                input=source, text=True, capture_output=True, check=False)
        assert parsed.returncode == 0, parsed.stderr
    assert '"</script>"' not in emit_panel_js("</script>", [])
    assert "MutationObserver" in snippets[3] and "querySelectorAll(sel)" in snippets[3]


def test_generated_panel_contract_and_security_gates():
    src = emit_panel_js("<Tools>", [
        {"type": "text", "value": "<img src=x onerror=alert(1)>"},
        {"type": "input", "id": "query", "label": "Query", "value": "old"},
        {"type": "checkbox", "id": "enabled", "label": "Enabled"},
        {"type": "button", "label": "Run", "action": "panelAction"},
        {"type": "link", "label": "Docs", "href": "https://example.org/"},
    ], panel_id="qa-panel")
    assert "role', 'dialog'" in src and "aria-label" in src
    assert "textContent = w.label ?? w.value" in src
    assert "noopener noreferrer" in src and "globalThis[w.action]" in src
    assert "setValue" in src and "setTitle" in src and "close: () => root.remove()" in src
    invalid = (
        [{"type": "link", "href": "javascript:alert(1)"}],
        [{"type": "text", "id": "dup"}, {"type": "input", "id": "dup"}],
    )
    for widgets in invalid:
        try:
            emit_panel_js("bad", widgets)
        except ValueError:
            pass
        else:
            raise AssertionError("unsafe URL / duplicate widget id passed panel gate")


def test_css_dom_and_observer_gate():
    doc = Document.from_html("<html><head></head><body><p id='app'>hello</p></body></html>")
    style = doc.create_element("style", {"id": "qa-style"})
    doc.select_one("head").append_child(style)
    style.text_content = "#app { color: rgb(4, 5, 6); }"
    assert doc.select_one("style#qa-style").text_content == "#app { color: rgb(4, 5, 6); }"
    assert "document.createElement('style')" in emit_inject_css_js("p { color: red; }", "qa")
    assert "node.remove()" in emit_remove_css_js("qa")
    observer = emit_on_appear_js(".late", "onLate")
    assert "new MutationObserver(scan)" in observer and "onLate(el)" in observer


def test_packaged_userscript_executes_under_javascript_runtime():
    meta = UserscriptMetadata(name="Gate QA", version="2.0.0",
                              matches=["https://example.test/*"], grants=["none"])
    code = package_userscript("", meta, js_body="console.log('WHISP535_SCRIPT_EXECUTED');")
    assert "// @match        https://example.test/*" in code
    assert "// @grant        none" in code and "'use strict'" in code
    node = shutil.which("node")
    assert node
    proc = subprocess.run([node, "-e", code], text=True, capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "WHISP535_SCRIPT_EXECUTED" in proc.stdout


def main() -> int:
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    for test in tests:
        test()
        print(f"  ok {test.__name__}")
    print(f"WHISP-535 PASS: browser JS/userscript gates ({len(tests)} tests)")
    print("WHISP535_JS_GATE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
