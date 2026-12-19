"""WHISP-537: ``ui.window(title, width, height)`` desktop & browser host.

A window host for ``std.ui`` trees with three honest runtimes:

* ``headless`` (default) - renders the full HTML document string;
  nothing is opened.  This is what tests drive.
* ``serve`` - a real ``http.server`` on localhost (ephemeral port by
  default) serving the *current* document at ``/`` (re-rendered per
  request, so reactive apps update live) and ``ok`` at ``/health``.
  Returns a :class:`WindowServer` context manager with ``.url``.
* ``desktop`` - shows the window via tkinter when a display exists.
  The desktop host renders the tree's plain text into a scrollable
  text widget (a documented limitation: pixel widgets are the
  browser host's job).  ``dry_run=True`` validates + reports the
  config without opening a display - used by tests and headless CI.

Content may be a VNode, a zero-arg render callable (auto-mounted
through the reactive system), or a ``ReactiveApp``.
"""
from __future__ import annotations

import html as _html
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional, Union
from urllib.parse import urlparse

from whisper_lang.ui.core import VNode, render_html
from whisper_lang.ui.reactive import ReactiveApp, mount

__all__ = ["Window", "WindowServer", "WindowConfig", "WindowError", "window"]


class WindowError(RuntimeError):
    pass


@dataclass
class WindowConfig:
    title: str = "Window"
    width: int = 900
    height: int = 640
    resizable: bool = True
    background: str = "#ffffff"

    def validate(self):
        if not isinstance(self.title, str) or not self.title.strip():
            raise WindowError("window title must be a non-empty string")
        for name in ("width", "height"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise WindowError(f"window {name} must be a positive int, got {v!r}")


class WindowServer:
    """Handle for a serving window; use as a context manager."""

    def __init__(self, server: ThreadingHTTPServer, thread: threading.Thread):
        self._server = server
        self._thread = thread
        host, port = server.server_address[:2]
        self.url = f"http://{host}:{port}/"

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


class Window:
    def __init__(self, title: str = "Window", width: int = 900, height: int = 640,
                 content=None, resizable: bool = True, background: str = "#ffffff"):
        self.config = WindowConfig(title=title, width=width, height=height,
                                   resizable=resizable, background=background)
        self.config.validate()
        self._app: Optional[ReactiveApp] = None
        self._static: Optional[VNode] = None
        if content is not None:
            self.set_content(content)

    # -- content --
    def set_content(self, content) -> "Window":
        if isinstance(content, ReactiveApp):
            self._app = content
            self._static = None
        elif isinstance(content, VNode):
            self._static = content
            self._app = None
        elif callable(content):
            self._app = mount(content)
            self._static = None
        else:
            raise WindowError(
                f"window content must be a VNode, render callable, or ReactiveApp, "
                f"got {type(content).__name__}")
        return self

    def resize(self, width: int, height: int) -> "Window":
        self.config.width = width
        self.config.height = height
        self.config.validate()
        return self

    def _content_html(self) -> str:
        if self._app is not None:
            return self._app.html()
        if self._static is not None:
            return render_html(self._static)
        return ""

    def _plain_text(self) -> str:
        node = self._app.tree if self._app is not None else self._static
        if node is None:
            return ""
        parts: list = []

        def walk(n):
            if isinstance(n, str):
                parts.append(n)
            elif isinstance(n, VNode):
                for c in n.children:
                    walk(c)
        walk(node)
        return " ".join(p.strip() for p in parts if p.strip())

    # -- rendering --
    def render_html_document(self) -> str:
        cfg = self.config
        body = self._content_html()
        return (
            "<!DOCTYPE html>\n"
            '<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{_html.escape(cfg.title)}</title>"
            "<style>"
            "html,body{margin:0;padding:0;height:100%;}"
            "body{font-family:Segoe UI,Arial,sans-serif;}"
            f"#window{{width:{cfg.width}px;height:{cfg.height}px;"
            f"background:{_html.escape(cfg.background, quote=True)};"
            "overflow:auto;box-sizing:border-box;padding:12px;}"
            "</style></head><body>"
            f'<div id="window">{body}</div>'
            "</body></html>\n"
        )

    # -- hosts --
    def run(self, host: str = "headless", port: int = 0, dry_run: bool = False):
        """Run under the chosen host.

        headless -> returns the HTML document string.
        serve    -> starts a localhost server; returns WindowServer.
        desktop  -> tkinter window (or, with dry_run=True, a config
                    report dict without opening a display).
        """
        if host == "headless":
            return self.render_html_document()
        if host == "serve":
            return self._serve(port)
        if host == "desktop":
            return self._desktop(dry_run=dry_run)
        raise WindowError(f"unknown window host {host!r} (headless|serve|desktop)")

    def _serve(self, port: int) -> WindowServer:
        window = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output quiet
                pass

            def do_GET(self):
                path = urlparse(self.path).path
                if path == "/health":
                    body, ctype = b"ok", "text/plain"
                elif path == "/":
                    body = window.render_html_document().encode("utf-8")
                    ctype = "text/html; charset=utf-8"
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return WindowServer(server, thread)

    def _desktop(self, dry_run: bool = False):
        report = {"title": self.config.title, "width": self.config.width,
                  "height": self.config.height, "resizable": self.config.resizable,
                  "dry_run": dry_run}
        if dry_run:
            return report
        try:
            import tkinter as tk
        except Exception as exc:  # ImportError or no display libs
            raise WindowError(
                "desktop host requires tkinter; use host='serve' or "
                "'headless' on this machine") from exc
        try:
            root = tk.Tk()
        except Exception as exc:
            raise WindowError(
                "desktop host requires a display; use host='serve' or "
                "'headless' on this machine") from exc
        root.title(self.config.title)
        root.geometry(f"{self.config.width}x{self.config.height}")
        if not self.config.resizable:
            root.resizable(False, False)
        text = tk.Text(root, wrap="word")
        text.insert("1.0", self._plain_text())
        text.pack(expand=True, fill="both")
        report["window"] = root
        return report

    def close(self):
        if self._app is not None:
            self._app.dispose()
            self._app = None

    def __repr__(self):
        return (f"Window(title={self.config.title!r}, "
                f"size={self.config.width}x{self.config.height})")


def window(title: str = "Window", width: int = 900, height: int = 640,
           content=None, **kw) -> Window:
    """``ui.window(title, width, height)`` factory."""
    return Window(title=title, width=width, height=height, content=content, **kw)
