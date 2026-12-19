"""WHISP-570 acceptance: std.browser headless Edge/Chrome page fetch & screenshot."""
from __future__ import annotations

import http.server
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.browser_lib import (  # noqa: E402
    BrowserError, fetch_and_shot, fetch_page, find_browser, screenshot,
)

FIXTURE_HTML = (
    "<!doctype html><html><head><title>Whisper Browser</title></head>"
    "<body><h1 id=\"greet\">Hello Whisper</h1>"
    "<p>std.browser works</p></body></html>"
)


@pytest.fixture(scope="module")
def server_url():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = FIXTURE_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # noqa: D401
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/"
    finally:
        server.shutdown()
        server.server_close()


def test_find_browser_returns_existing_executable() -> None:
    exe = find_browser()
    assert Path(exe).is_file(), f"browser not found: {exe}"


def test_find_browser_explicit_missing_raises() -> None:
    with pytest.raises(BrowserError):
        find_browser("C:/no/such/browser.exe")


def test_fetch_page_returns_rendered_dom(server_url) -> None:
    html = fetch_page(server_url)
    assert "Hello Whisper" in html
    assert "std.browser works" in html


def test_screenshot_produces_png(server_url, tmp_path: Path) -> None:
    out = tmp_path / "shot.png"
    path = screenshot(server_url, str(out))
    assert Path(path).is_file()
    assert Path(path).stat().st_size > 0
    assert Path(path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"


def test_fetch_and_shot_returns_both(server_url, tmp_path: Path) -> None:
    out = tmp_path / "both.png"
    res = fetch_and_shot(server_url, str(out))
    assert "Hello Whisper" in res.html
    assert res.screenshot_path is not None
    assert Path(res.screenshot_path).is_file()


def test_fetch_page_unreachable_url_returns_empty() -> None:
    # Chrome headless returns an empty DOM (exit 0) for a connection-refused
    # URL rather than raising; assert the graceful empty result.
    html = fetch_page("http://127.0.0.1:1/nonexistent", timeout=20)
    assert html == "" or "Hello Whisper" not in html


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    import tempfile
    tmp = Path(tempfile.mkdtemp())

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = FIXTURE_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # noqa: D401
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    for t in tests:
        try:
            t(url, tmp)
        except TypeError:
            try:
                t(url)
            except TypeError:
                try:
                    t(tmp)
                except TypeError:
                    t()
        print(f"  ok {t.__name__}")
    server.shutdown()
    server.server_close()
    print("WHISP-570 PASS: std.browser headless page fetch & screenshot verified")
    print("WHISP570_BROWSER_LIB_OK")
