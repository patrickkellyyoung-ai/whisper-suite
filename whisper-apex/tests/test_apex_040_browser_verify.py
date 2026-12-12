"""APEX-040 acceptance: detects failed clicks/missing elements accurately.

pytest tests/test_apex_040_browser_verify.py — fake-driver unit checks
(URL/text/visibility/console, aggregated failures, failed-click scenarios)
plus a real Edge/Playwright pass against a local HTTP page when available.
"""
import http.server
import os
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apex.tools.browser_verify import (  # noqa: E402
    BrowserVerificationError,
    ConsoleCollector,
    assert_page,
    verify_page,
)


class FakeLocator:
    def __init__(self, page, selector):
        self.page, self.selector = page, selector

    def _entry(self):
        return self.page.elements.get(self.selector)

    def count(self):
        return 1 if self._entry() is not None else 0

    def is_visible(self):
        e = self._entry()
        return bool(e and e["visible"])

    def inner_text(self):
        e = self._entry()
        if e is None:
            raise RuntimeError(f"locator {self.selector} not found")
        return e["text"]


class FakePage:
    def __init__(self):
        self.url = "http://app.local/home"
        self.elements = {
            "#status": {"visible": True, "text": "Loaded OK"},
            "#spinner": {"visible": False, "text": ""},
        }
        self._handlers = {}

    def locator(self, selector):
        return FakeLocator(self, selector)

    def on(self, event, handler):
        self._handlers.setdefault(event, []).append(handler)

    def emit_console(self, type_, text):
        class Msg:
            pass
        m = Msg(); m.type, m.text = type_, text
        for h in self._handlers.get("console", []):
            h(m)

    def click(self, selector):
        # Simulate an app whose button is broken: clicking #next does NOT navigate.
        if selector == "#next":
            return


class FakeDriverTests(unittest.TestCase):
    def test_all_checks_pass_on_healthy_page(self):
        page = FakePage()
        collector = ConsoleCollector().attach(page)
        report = assert_page(
            page, url="http://app.local/home", url_contains="/home",
            text_checks=[("#status", "Loaded")],
            visible_selectors=["#status"], hidden_selectors=["#spinner"],
            console_errors=collector.errors)
        self.assertTrue(report.passed and report.checks_run == 6)

    def test_failed_click_detected_by_url_and_text(self):
        page = FakePage()
        page.click("#next")  # broken button: no navigation happens
        report = verify_page(page, url_contains="/step2",
                             text_checks=[("#status", "Step 2")])
        self.assertFalse(report.passed)
        joined = "\n".join(report.failures)
        self.assertIn("/step2", joined)
        self.assertIn("#status", joined)
        with self.assertRaises(BrowserVerificationError) as ctx:
            assert_page(page, url_contains="/step2")
        self.assertIn("browser verification failed", str(ctx.exception))

    def test_missing_and_hidden_elements_reported_precisely(self):
        page = FakePage()
        report = verify_page(page, visible_selectors=["#does-not-exist", "#spinner"],
                             text_checks=[("#ghost", "boo")],
                             hidden_selectors=["#status"])
        self.assertFalse(report.passed)
        joined = "\n".join(report.failures)
        self.assertIn("#does-not-exist", joined)
        self.assertIn("#spinner", joined)
        self.assertIn("#ghost", joined)
        self.assertIn("#status", joined)

    def test_console_errors_detected(self):
        page = FakePage()
        collector = ConsoleCollector().attach(page)
        page.emit_console("warning", "just a warning")
        page.emit_console("error", "TypeError: boom")
        self.assertEqual(collector.warnings, ["just a warning"])
        report = verify_page(page, console_errors=collector.errors)
        self.assertFalse(report.passed)
        self.assertIn("boom", report.failures[0])

    def test_url_regex(self):
        page = FakePage()
        self.assertTrue(verify_page(page, url_matches=r"/home$").passed)
        self.assertFalse(verify_page(page, url_matches=r"/step\d+").passed)


def _edge_available():
    import importlib.util
    return (importlib.util.find_spec("playwright") is not None and
            (Path(os.environ.get("ProgramFiles(x86)", "")) /
             "Microsoft" / "Edge" / "Application" / "msedge.exe").is_file())


@unittest.skipUnless(_edge_available(), "requires Playwright + Edge")
class RealBrowserTests(unittest.TestCase):
    HTML = (b"<!doctype html><html><head><title>T</title></head><body>"
            b"<h1 id='ok'>Real Page Loaded</h1><button id='go'>Go</button>"
            b"<script>document.getElementById('go').onclick=()=>{"
            b"document.getElementById('ok').textContent='Clicked OK';"
            b"history.pushState({},'', '/step2');};</script></body></html>")

    def test_real_edge_verify_after_click(self):
        from playwright.sync_api import sync_playwright
        html = self.HTML

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = html
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            edge = (Path(os.environ["ProgramFiles(x86)"]) / "Microsoft" / "Edge" /
                    "Application" / "msedge.exe")
            with sync_playwright() as pw:
                browser = pw.chromium.launch(executable_path=str(edge), headless=True)
                try:
                    page = browser.new_page()
                    collector = ConsoleCollector().attach(page)
                    page.goto(base + "/")
                    assert_page(page, url_contains="/", text_checks=[("#ok", "Real Page")],
                                visible_selectors=["#go"], console_errors=collector.errors)
                    page.click("#go")
                    assert_page(page, url_contains="/step2",
                                text_checks=[("#ok", "Clicked OK")],
                                console_errors=collector.errors)
                    # Console error detection on the real page:
                    page.evaluate("console.error('boom-real')")
                    page.wait_for_timeout(300)
                    report = verify_page(page, console_errors=collector.errors)
                    self.assertFalse(report.passed)
                    self.assertIn("boom-real", report.failures[0])
                finally:
                    browser.close()
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("PASS: failed clicks, missing elements and console errors detected accurately")
    print("ATLAS-040 PASS: browser state verification (URL/DOM/visibility/console)")
    raise SystemExit(0)
