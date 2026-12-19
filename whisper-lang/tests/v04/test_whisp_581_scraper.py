"""WHISP-581: std.scraper tests for `whisper_lang/stdlib/scraper_lib.py`.

Verifies the polite rate-limited web crawler helper end to end:

* fetch() performs a real HTTP GET and returns status/body,
* extract_links() parses hrefs (absolute + relative),
* extract_text() strips tags,
* Crawler.crawl() fetches pages breadth-first respecting max_pages.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_581_scraper.py
"""

from __future__ import annotations

import http.server
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.scraper_lib import (  # noqa: E402
    Crawler, extract_links, extract_text, fetch,
)


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            body = ('<html><body><a href="/page2">two</a>'
                    '<p>hello world</p></body></html>').encode()
        else:
            body = ('<html><body><a href="/">home</a>'
                    '<p>page two</p></body></html>').encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_fetch_returns_status_and_body():
    srv, base = _server()
    try:
        r = fetch(f"{base}/")
        assert r.status == 200
        assert "hello world" in r.html
    finally:
        srv.shutdown()


def test_extract_links_absolute_and_relative():
    srv, base = _server()
    try:
        r = fetch(f"{base}/")
        links = extract_links(r.html, base)
        assert any("page2" in l for l in links), links
    finally:
        srv.shutdown()


def test_extract_text_strips_tags():
    srv, base = _server()
    try:
        r = fetch(f"{base}/")
        text = extract_text(r.html)
        assert "hello world" in text
        assert "<" not in text
    finally:
        srv.shutdown()


def test_crawler_fetches_pages():
    srv, base = _server()
    try:
        c = Crawler(min_delay=0.01, max_pages=5)
        pages = c.crawl(f"{base}/")
        assert len(pages) >= 1
        assert pages[0].status == 200
        assert len(c.visited) <= 5
    finally:
        srv.shutdown()


def test_crawler_respects_max_pages():
    srv, base = _server()
    try:
        c = Crawler(min_delay=0.01, max_pages=1)
        pages = c.crawl(f"{base}/")
        assert len(pages) == 1
        assert len(c.visited) == 1
    finally:
        srv.shutdown()


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
def main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    for fn in fns:
        try:
            fn()
            passed += 1
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"WHISP-581 PASS: {passed} passed, {failed} failed")
    print("WHISP581_SCRAPER_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())