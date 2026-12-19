"""Real browser controls -> HTTP bridge -> standalone WhisperDebugger."""
import threading
import time
import sys
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ide.debug_bridge import DebuggerBridge
from ide.server import make_handler

SOURCE = "fn main():\n    let x = 1\n    x += 2\n    return x\n"


def wait_state(bridge, session, expected):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        snapshot = bridge.handle({"action": "status", "session": session})
        if snapshot["state"] == expected:
            return snapshot
        time.sleep(0.005)
    raise AssertionError(f"expected {expected}, got {snapshot}")


def test_real_debugger_step_continue_stop_and_session_ownership():
    bridge = DebuggerBridge()
    try:
        start = bridge.handle({"action": "start", "source": SOURCE, "breakpoints": [0]})
        session = start["session"]
        assert wait_state(bridge, session, "paused")["locals"] == {}
        bridge.handle({"action": "step-over", "session": session})
        paused = wait_state(bridge, session, "paused")
        assert paused["locals"] == {"x": 1} and paused["ip"] == 1
        with pytest.raises(ValueError, match="stale"):
            bridge.handle({"action": "stop", "session": "other-client"})
        bridge.handle({"action": "continue", "session": session})
        finished = wait_state(bridge, session, "finished")
        assert finished["return_value"] == 3 and finished["locals"] == {"x": 3}
        restarted = bridge.handle({"action": "start", "source": SOURCE, "breakpoints": [0]})
        assert restarted["session"] != session
        wait_state(bridge, restarted["session"], "paused")
        bridge.handle({"action": "stop", "session": restarted["session"]})
        assert wait_state(bridge, restarted["session"], "stopped")["ip"] == 0
    finally:
        bridge.close()


def test_running_pause_is_acknowledged_between_real_statements():
    bridge = DebuggerBridge()
    source = "fn main():\n    let x = 0\n" + "    x += 1\n" * 20000 + "    return x\n"
    try:
        session = bridge.handle({"action": "start", "source": source})["session"]
        bridge.handle({"action": "pause", "session": session})
        paused = wait_state(bridge, session, "paused")
        assert paused["ip"] < 20002
        bridge.handle({"action": "stop", "session": session})
        wait_state(bridge, session, "stopped")
    finally:
        bridge.close()


def test_actual_runtime_failure_is_not_a_success_snapshot():
    bridge = DebuggerBridge()
    try:
        session = bridge.handle({"action": "start", "source": "fn main():\n    return 1 / 0\n"})["session"]
        failed = wait_state(bridge, session, "failed")
        assert "ZeroDivisionError" in failed["error"]
        with pytest.raises(ValueError):
            bridge.handle({"action": "continue", "session": session})
    finally:
        bridge.close()


@pytest.fixture()
def page():
    html = b"""<!doctype html><textarea id="source"></textarea><div id="controls"></div>
<script type="module">
import {DebugControls,httpDebugTransport} from './debug_controls.js';
window.controls=new DebugControls(document.querySelector('#controls'),{
transport:httpDebugTransport(location.origin),source:()=>document.querySelector('textarea').value,pollInterval:20});
window.ready=true;
</script>"""

    class Handler(make_handler()):
        def do_GET(self):
            if self.path == "/":
                data, mime = html, "text/html"
            elif self.path in ("/debug_controls.js", "/js/debug_controls.js"):
                data, mime = (ROOT / "ide" / "js" / "debug_controls.js").read_bytes(), "text/javascript"
            elif self.path == "/js/inline_diag.js":
                data, mime = (ROOT / "ide" / "js" / "inline_diag.js").read_bytes(), "text/javascript"
            elif (self.path.startswith("/js/") and self.path.endswith(".js")
                  and "/" not in self.path[4:] and "\\" not in self.path[4:]):
                data, mime = (ROOT / "ide" / "js" / self.path[4:]).read_bytes(), "text/javascript"
            elif self.path == "/index.html":
                data = (ROOT / "ide" / "index.html").read_bytes().replace(
                    b"<head>", b"<head><script>window.WHISPER_BRIDGE_HTTP=location.origin;</script>", 1)
                mime = "text/html"
            else:
                return super().do_GET()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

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


def test_real_edge_buttons_execute_and_inspect_source(page):
    page.locator("#source").fill(SOURCE)
    page.locator("[data-debug-action=start]").click()
    page.wait_for_function("controls.snapshot.state === 'paused'")
    assert page.locator("[data-debug-action=continue]").is_enabled()
    assert page.locator("[data-debug-action=pause]").is_disabled()
    page.locator("[data-debug-action=step-over]").click()
    page.wait_for_function("controls.snapshot.state === 'paused' && controls.snapshot.ip === 1")
    assert page.evaluate("controls.snapshot.locals.x") == 1
    page.locator("[data-debug-action=continue]").click()
    page.wait_for_function("controls.snapshot.state === 'finished'")
    assert page.evaluate("controls.snapshot.return_value") == 3
    page.locator("[data-debug-action=start]").click()
    page.wait_for_function("controls.snapshot.state === 'paused'")
    page.locator("[data-debug-action=stop]").click()
    page.wait_for_function("controls.snapshot.state === 'stopped'")
    assert page.locator("[data-debug-action=start]").is_enabled()


def test_mounted_ide_debug_controls_use_the_real_bridge(page):
    page.goto(page.url + "index.html")
    page.wait_for_function("Boolean(window.whisperDebugControls)")
    page.locator("#editor").fill(SOURCE)
    page.locator("#debug-controls [data-debug-action=start]").click()
    page.wait_for_function("whisperDebugControls.snapshot.state === 'paused'")
    page.locator("#debug-controls [data-debug-action=step-over]").click()
    page.wait_for_function("whisperDebugControls.snapshot.ip === 1 && whisperDebugControls.snapshot.state === 'paused'")
    assert page.evaluate("whisperDebugControls.snapshot.locals.x") == 1
    page.locator("#debug-controls [data-debug-action=stop]").click()
    page.wait_for_function("whisperDebugControls.snapshot.state === 'stopped'")


def test_bridge_errors_are_visible_and_invalid_commands_rejected(page):
    page.locator("#source").fill("fn main():\n    return 1 / 0\n")
    page.locator("[data-debug-action=start]").click()
    page.wait_for_function("controls.snapshot.state === 'paused'")
    page.locator("[data-debug-action=continue]").click()
    page.wait_for_function("controls.snapshot.state === 'failed'")
    assert "ZeroDivisionError" in page.locator("[data-debug-status]").text_content()
    result = page.evaluate("""async () => {
      try {await controls.command('continue');} catch(error){return error.message;}
    }""")
    assert "Cannot continue" in result
    page.evaluate("controls.dispose()")
    assert page.locator("[data-debug-action]").count() == 0


def main() -> int:
    rc = pytest.main([__file__, str(ROOT / "tests" / "test_whisp_124_inline_diag.py"), "-q"])
    if rc == 0:
        print("WHISP132_DEBUG_CONTROLS_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
