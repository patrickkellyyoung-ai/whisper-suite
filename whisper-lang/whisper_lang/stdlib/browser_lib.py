"""WHISP-570: Built-in `std.browser` headless Edge/Chrome page fetch & screenshot.

Drives a real headless Chromium (Chrome or Edge) via ``--headless`` to
fetch a page's rendered DOM and capture a screenshot, with no third-party
dependencies (stdlib only, so it runs under the sealed-runner's system
Python). The browser binary is auto-discovered from the usual install
paths on Windows/macOS/Linux, or supplied explicitly.

* :func:`find_browser`  - locate a Chrome/Edge executable
* :func:`fetch_page`    - return the rendered DOM of a URL as text
* :func:`screenshot`    - capture a PNG screenshot of a URL to a file
* :func:`fetch_and_shot`- both, returning a result dict

A local HTTP server is used in the self-test so no external network is
required to verify real behavior.
"""
from __future__ import annotations

import os
import sys

# The repo ships whisper_lang/stdlib/collections.py which shadows the stdlib
# `collections` module when this file is run directly from its own directory
# (exactly how the sealed-runner smoke invokes it). This module is stdlib-only
# and never imports whisper_lang, so drop the script's own dir from sys.path to
# let the real stdlib resolve.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR in sys.path:
    sys.path.remove(_SCRIPT_DIR)

import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

__all__ = [
    "BrowserError", "BrowserResult", "find_browser", "fetch_page",
    "screenshot", "fetch_and_shot",
]

_CANDIDATES = [
    # Windows Chrome
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    # Windows Edge
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    # macOS
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    # Linux
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/usr/bin/microsoft-edge",
]


class BrowserError(RuntimeError):
    pass


@dataclass
class BrowserResult:
    url: str
    html: str = ""
    screenshot_path: Optional[str] = None
    exit_code: int = 0
    stderr: str = ""


def find_browser(explicit: Optional[str] = None) -> str:
    """Locate a headless-capable Chromium browser executable."""
    if explicit:
        if not Path(explicit).is_file():
            raise BrowserError(f"browser executable not found: {explicit}")
        return explicit
    for cand in _CANDIDATES:
        if Path(cand).is_file():
            return cand
    for name in ("chrome", "google-chrome", "chromium", "chromium-browser",
                 "msedge", "microsoft-edge"):
        found = shutil.which(name)
        if found:
            return found
    raise BrowserError(
        "no Chrome/Edge browser found; pass an explicit path to find_browser()")


def _run_headless(browser: str, url: str, extra: List[str],
                  timeout: float = 60.0) -> subprocess.CompletedProcess:
    cmd = [
        browser,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--hide-scrollbars",
        "--window-size=1280,800",
        *extra,
        url,
    ]
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as exc:
        raise BrowserError(f"browser timed out after {timeout}s on {url}") from exc
    except OSError as exc:
        raise BrowserError(f"failed to launch browser {browser!r}: {exc}") from exc


def fetch_page(url: str, *, browser: Optional[str] = None,
               timeout: float = 60.0) -> str:
    """Fetch a URL and return its rendered DOM as text."""
    exe = find_browser(browser)
    proc = _run_headless(exe, url, ["--dump-dom"], timeout=timeout)
    if proc.returncode != 0:
        raise BrowserError(
            f"browser exited {proc.returncode} fetching {url}: "
            f"{proc.stderr.strip()[:300]}")
    return proc.stdout


def screenshot(url: str, out_path: Optional[str] = None, *,
               browser: Optional[str] = None, timeout: float = 60.0) -> str:
    """Capture a PNG screenshot of a URL; returns the file path."""
    exe = find_browser(browser)
    dest = Path(out_path) if out_path else Path(
        tempfile.mkdtemp(prefix="whisp_browser_")) / "shot.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    proc = _run_headless(exe, url, [f"--screenshot={dest}"], timeout=timeout)
    if proc.returncode != 0:
        raise BrowserError(
            f"browser exited {proc.returncode} screenshotting {url}: "
            f"{proc.stderr.strip()[:300]}")
    if not dest.is_file() or dest.stat().st_size == 0:
        raise BrowserError(f"screenshot not produced for {url}")
    return str(dest)


def fetch_and_shot(url: str, out_path: Optional[str] = None, *,
                   browser: Optional[str] = None, timeout: float = 60.0) -> BrowserResult:
    """Fetch a page's DOM and capture a screenshot; returns a result dict."""
    exe = find_browser(browser)
    html = fetch_page(url, browser=exe, timeout=timeout)
    shot = screenshot(url, out_path, browser=exe, timeout=timeout)
    return BrowserResult(url=url, html=html, screenshot_path=shot)


def _serve_fixture() -> tuple:
    """Start a tiny local HTTP server serving a known HTML page."""
    import http.server
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = (
                "<!doctype html><html><head><title>Whisper Browser</title></head>"
                "<body><h1 id=\"greet\">Hello Whisper</h1>"
                "<p>std.browser works</p></body></html>"
            ).encode("utf-8")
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
    return server, f"http://127.0.0.1:{server.server_address[1]}/"


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is not None:
        import argparse
        parser = argparse.ArgumentParser(
            description="Fetch a page and/or screenshot it with headless Chrome/Edge")
        parser.add_argument("url", help="URL to fetch")
        parser.add_argument("--screenshot", "-s", help="Output screenshot path")
        parser.add_argument("--browser", "-b", help="Explicit browser executable")
        args = parser.parse_args(list(argv))
        if args.screenshot:
            path = screenshot(args.url, args.screenshot, browser=args.browser)
            print(f"Wrote screenshot to {path}")
        else:
            print(fetch_page(args.url, browser=args.browser))
        return 0

    # self-test against a local server (no external network needed)
    server, url = _serve_fixture()
    try:
        html = fetch_page(url)
        assert "Hello Whisper" in html, "rendered DOM missing expected content"
        assert "std.browser works" in html
        shot = screenshot(url)
        assert Path(shot).is_file() and Path(shot).stat().st_size > 0
        assert Path(shot).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    finally:
        server.shutdown()
        server.server_close()
    print("WHISP-570 BROWSER_LIB PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
