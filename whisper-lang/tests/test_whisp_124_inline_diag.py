"""Real Edge DOM squiggles consuming actual standalone compiler diagnostics."""
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from whisper_lang.cli.lsp import _diagnostics
from ide.server import make_handler


@pytest.fixture()
def page():
    module = ROOT / "ide" / "js" / "inline_diag.js"
    html = b"""<!doctype html><style>textarea{width:320px;height:100px;font:14px/21px monospace;padding:8px;border:1px solid;box-sizing:border-box}</style>
<textarea id="editor"></textarea><script type="module">
import {InlineDiagnostics,rangeToOffsets,diagnosticsFromCheck} from './inline_diag.js';
window.diag = new InlineDiagnostics(document.querySelector('textarea'),{uri:'file:///sample.wh',version:1});
window.offsets=rangeToOffsets;window.fromCheck=diagnosticsFromCheck;window.ready=true;
</script>"""

    class Handler(make_handler()):
        def do_GET(self):
            if self.path == "/":
                data, mime = html, "text/html"
            elif self.path in ("/inline_diag.js", "/js/inline_diag.js"):
                data, mime = module.read_bytes(), "text/javascript"
            elif (self.path.startswith("/js/") and self.path.endswith(".js")
                  and "/" not in self.path[4:] and "\\" not in self.path[4:]):
                data, mime = (ROOT / "ide" / "js" / self.path[4:]).read_bytes(), "text/javascript"
            elif self.path == "/index.html":
                data = (ROOT / "ide" / "index.html").read_bytes().replace(
                    b"<head>", b"<head><script>window.WHISPER_BRIDGE_HTTP=location.origin;</script>", 1)
                mime = "text/html"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                executable_path=r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                headless=True)
            try:
                page = browser.new_page()
                page.goto(f"http://127.0.0.1:{server.server_port}")
                page.wait_for_function("window.ready === true")
                yield page
            finally:
                browser.close()
    finally:
        Handler.debug_bridge.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def apply(page, text, diagnostics, version=1):
    payload = {"uri": "file:///sample.wh", "version": version, "text": text, "diagnostics": diagnostics}
    return page.evaluate("""payload => {
      diag.setDocument(payload.uri,payload.text,payload.version);
      return diag.applyDiagnostics(payload);
    }""", payload)


def test_real_compiler_diagnostic_range_and_safe_message(page):
    text = "let x = 1\nprint(missing)\n"
    diagnostic = _diagnostics("file:///sample.wh", text)
    assert diagnostic["diagnostics"]
    assert apply(page, text, diagnostic["diagnostics"])["applied"]
    marker = page.locator(".wh-inline-diagnostic").first
    assert marker.get_attribute("data-start") == "10"
    assert marker.get_attribute("title") == diagnostic["diagnostics"][0]["message"]
    assert marker.evaluate("element => getComputedStyle(element).textDecorationStyle") == "wavy"
    assert page.locator(".wh-inline-mirror").text_content() == text
    assert page.evaluate("fromCheck(['line 2: undefined name'])")[0]["range"]["start"]["line"] == 1


def test_mounted_ide_check_button_uses_real_backend(page):
    page.goto(page.url + "index.html")
    page.wait_for_selector(".wh-inline-overlay", state="attached")
    page.locator("#editor").fill("let x = 1\nprint(missing)\n")
    page.locator("#btn-check").click()
    page.wait_for_selector(".wh-inline-diagnostic", state="attached")
    assert "missing" in page.locator(".wh-inline-diagnostic").first.get_attribute("title")
    assert "missing" in page.locator("#output").text_content()


def test_utf16_multiline_overlaps_and_zero_width_ranges(page):
    text = "a\U0001f600b\nsecond\n"
    diagnostics = [
        {"range": {"start": {"line": 0, "character": 3}, "end": {"line": 1, "character": 3}}, "message": "outer"},
        {"range": {"start": {"line": 1, "character": 0}, "end": {"line": 1, "character": 2}}, "message": "inner", "severity": 2},
        {"range": {"start": {"line": 2, "character": 0}, "end": {"line": 2, "character": 0}}, "message": "EOF"},
    ]
    assert apply(page, text, diagnostics)["count"] == 3
    assert page.locator(".wh-inline-mirror").text_content() == text
    assert page.locator(".wh-inline-diagnostic").first.get_attribute("data-start") == "3"
    assert "outer\ninner" in page.locator(".wh-inline-mirror").inner_html()
    assert page.locator(".wh-inline-diagnostic").last.get_attribute("data-start") == "12"
    assert page.evaluate("offsets('a\\r\\nb', {start:{line:1,character:0},end:{line:1,character:1}})") == {"start": 3, "end": 4}


def test_edit_clears_squiggles_stale_or_other_document_rejected(page):
    diagnostic = {"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}}, "message": "bad"}
    apply(page, "x", [diagnostic])
    result = page.evaluate("""diagnostic => {
      const editor=document.querySelector('textarea');
      editor.value='fixed';editor.dispatchEvent(new Event('input'));
      return diag.applyDiagnostics({uri:diag.uri,version:1,diagnostics:[diagnostic]});
    }""", diagnostic)
    assert result == {"applied": False, "reason": "stale-version"}
    assert page.locator(".wh-inline-diagnostic").count() == 0
    assert page.locator(".wh-inline-mirror").text_content() == "fixed"
    assert page.evaluate("diag.applyDiagnostics({uri:'other.wh',version:2,diagnostics:[]}).reason") == "different-document"


def test_messages_cannot_inject_dom_and_invalid_ranges_fail_atomically(page):
    message = '<img src=x onerror="window.injected=true">'
    diagnostic = {"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}}, "message": message}
    apply(page, "<hello>", [diagnostic])
    assert page.locator("img").count() == 0
    assert page.locator(".wh-inline-diagnostic").get_attribute("title") == message
    assert page.evaluate("window.injected === undefined")
    result = page.evaluate("""() => {
      try {diag.applyDiagnostics({uri:diag.uri,version:1,diagnostics:[
        {range:{start:{line:99,character:0},end:{line:99,character:1}},message:'invalid'}]});}
      catch(error){return error.name;}
    }""")
    assert result == "RangeError"
    assert page.locator(".wh-inline-diagnostic").get_attribute("title") == message


def test_scroll_resize_and_disposal(page):
    text = "\n".join("line " + str(index) for index in range(100))
    diagnostic = {"range": {"start": {"line": 50, "character": 0}, "end": {"line": 50, "character": 4}}, "message": "middle"}
    apply(page, text, [diagnostic])
    state = page.evaluate("""() => {
      const editor=document.querySelector('textarea');
      editor.scrollTop=900;editor.dispatchEvent(new Event('scroll'));
      return {scroll:editor.scrollTop, transform:diag.mirror.style.transform,
        events:getComputedStyle(diag.overlay).pointerEvents};
    }""")
    assert state["scroll"] > 0
    assert f"-{state['scroll']}px" in state["transform"]
    assert state["events"] == "none"
    page.evaluate("diag.dispose()")
    assert page.locator(".wh-inline-overlay").count() == 0
    assert page.locator("textarea").input_value() == text


def main() -> int:
    rc = pytest.main([__file__, "-q"])
    if rc == 0:
        print("WHISP124_INLINE_DIAG_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
