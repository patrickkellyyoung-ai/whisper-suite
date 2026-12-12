import http.client
import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas.api.logs import recent_logs
from atlas.api.server import AtlasHTTPServer, _Handler, create_server
from atlas.logging_util import JsonlRuntimeLogger


class RuntimeLogsTests(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("playwright") and
        (Path(os.environ.get("ProgramFiles(x86)", "")) /
         "Microsoft" / "Edge" / "Application" / "msedge.exe").is_file(),
        "live dashboard test requires installed Playwright and Edge")
    def test_live_dashboard_dom_updates_without_reload(self):
        from playwright.sync_api import sync_playwright

        dashboard = Path(__file__).resolve().parents[1] / "dashboard"

        class DashboardHandler(_Handler):
            def do_GET(self):
                if self.path.startswith("/v1/atlas/logs"):
                    raw = recent_logs(self.server.log_path)["events"] if self.server.log_path else []
                    events = [{**e, "component": e.get("subsystem"), "message": e.get("event")} for e in raw]
                    self._send_json(200, {"logs": events}, "/v1/atlas/logs")
                    return
                files = {"/": (dashboard / "index.html", "text/html"),
                         "/js/logs.js": (dashboard / "js" / "logs.js", "text/javascript")}
                asset = files.get(self.path)
                if asset is None and self.path.startswith("/js/"):
                    candidate = dashboard / "js" / Path(self.path).name
                    if candidate.is_file():
                        asset = (candidate, "text/javascript")
                if asset:
                    self._send_text(200, asset[0].read_text(encoding="utf-8"), self.path, asset[1])
                    return
                super().do_GET()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runtime.jsonl"
            logger = JsonlRuntimeLogger(path, console_stream=io.StringIO())
            logger.info("http", "request_accepted")
            server = AtlasHTTPServer(("127.0.0.1", 0), DashboardHandler, log_path=path)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with sync_playwright() as playwright:
                    edge = (Path(os.environ["ProgramFiles(x86)"]) /
                            "Microsoft" / "Edge" / "Application" / "msedge.exe")
                    browser = playwright.chromium.launch(executable_path=str(edge), headless=True)
                    try:
                        page = browser.new_page()
                        page.goto(f"http://127.0.0.1:{server.server_address[1]}/")
                        output = page.locator("#runtime-logs .log-line")
                        output.first.wait_for(state="attached")
                        page.wait_for_function(
                            "document.querySelector('#runtime-logs').textContent.includes('request_accepted')")
                        page.evaluate("window.logTestMarker = 17")
                        logger.info("backend", "<script>window.injection = 1</script>")
                        page.wait_for_function(
                            "document.querySelector('#runtime-logs').textContent.includes('window.injection')",
                            timeout=10000)
                        self.assertEqual(page.evaluate("window.logTestMarker"), 17)
                        self.assertIsNone(page.evaluate("window.injection"))
                        self.assertIn("request_accepted", page.locator("#runtime-logs").inner_text())
                        self.assertIn("window.injection", page.locator("#runtime-logs").inner_text())
                    finally:
                        browser.close()
            finally:
                server.shutdown()
                server.server_close()
                thread.join(5)
            self.assertFalse(thread.is_alive())

    def test_real_logger_http_updates_and_filter(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runtime.jsonl"
            logger = JsonlRuntimeLogger(path, console_stream=io.StringIO())
            first = logger.info("http", "request_accepted", request_id="live-1")
            server = create_server(log_path=path)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            connection = http.client.HTTPConnection(*server.server_address, timeout=5)
            try:
                connection.request("GET", "/api/logs")
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(json.loads(response.read())["events"], [first])
                second = logger.info("backend", "decode_started", tokens=4)
                connection.request("GET", "/api/logs?subsystem=backend")
                response = connection.getresponse()
                self.assertEqual(json.loads(response.read())["events"], [second])
                connection.request("GET", "/api/logs?limit=0")
                response = connection.getresponse()
                self.assertEqual(response.status, 400)
                response.read()
            finally:
                connection.close()
                server.shutdown()
                server.server_close()
                thread.join(5)
            self.assertFalse(thread.is_alive())

    def test_partial_line_bounded_tail_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "runtime.jsonl"
            path.write_text('{"event":"old"}\n{"event":"new"}\n{"unfinished":')
            result = recent_logs(path, limit=1)
            self.assertEqual(result["events"], [{"event": "new"}])
            self.assertTrue(result["truncated"])
            path.write_text('{"event":"old"}\n{"event":"new"}\n')
            result = recent_logs(path, max_bytes=20)
            self.assertEqual(result["events"], [{"event": "new"}])
            path.write_text('{"broken":}\n')
            with self.assertRaises(ValueError):
                recent_logs(path)


if __name__ == "__main__":
    unittest.main()
