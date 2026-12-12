"""ATLAS-269: static asset server with a strict CSP and localhost-only CORS.

Serves the local web dashboard (``whisper_atlas/dashboard`` by default) from a
stdlib-only ``ThreadingHTTPServer`` that refuses to act as a cross-origin
surface.  Every response carries a strict Content-Security-Policy plus the
usual hardening headers, and every request is vetted before a single byte of
file content is read:

* **Host allow-list** - a request whose ``Host`` header is not ``localhost``,
  ``127.0.0.1`` or ``[::1]`` is rejected with 421.  This is the DNS-rebinding
  defence: a hostile page cannot reach a local server through an attacker
  domain that merely resolves to 127.0.0.1.
* **Origin allow-list** - if an ``Origin`` header is present it must be a
  localhost origin, otherwise the request is rejected with 403 and no
  ``Access-Control-Allow-Origin`` is ever sent.  Cross-origin JS therefore
  cannot read responses, and credentialed fetch cannot be made to work.
* **Path containment** - the request path is percent-decoded, normalised, and
  resolved against the root; anything that escapes the root (``..``,
  absolute paths, symlinks pointing outside) is a 403.
* **No dotfiles / no source files** - leading-dot segments and non-allow-listed
  extensions are 404, so ``.env``, ``.git``, ``*.py`` or ``*.db`` beside the
  assets are never exposed.
* **Read-only** - only ``GET`` and ``HEAD`` exist; every other method is 405.

Responses are ``ETag``/``Last-Modified`` aware and answer ``If-None-Match`` and
``If-Modified-Since`` with 304.  Content types come from a fixed table and are
always accompanied by ``X-Content-Type-Options: nosniff``, so an HTML file
cannot be sniffed out of a ``.txt``.

Run ``python static.py`` for the self-test (it starts a real server on an
ephemeral port and performs real HTTP requests against it).
"""
from __future__ import annotations

import argparse
import email.utils
import hashlib
import mimetypes
import os
import posixpath
import threading
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080

#: A dashboard asset root, relative to this file: ``whisper_atlas/dashboard``.
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "dashboard"

#: Hostnames accepted in the ``Host`` header (DNS-rebinding guard).
LOCAL_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})

#: Origins allowed to read responses.  Any other Origin is rejected outright.
LOCAL_ORIGINS = frozenset({
    "http://localhost",
    "http://127.0.0.1",
    "http://[::1]",
    "https://localhost",
    "https://127.0.0.1",
    "https://[::1]",
})

#: Strict CSP.  No inline script, no eval, no framing, no remote anything.
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' data:; "
    "font-src 'self'; "
    "connect-src 'self'; "
    "media-src 'self'; "
    "object-src 'none'; "
    "frame-src 'none'; "
    "frame-ancestors 'none'; "
    "base-uri 'none'; "
    "form-action 'none'; "
    "upgrade-insecure-requests"
)

#: Extensions the dashboard is allowed to ship.  Everything else is 404, so a
#: stray ``.env`` / ``.py`` / ``.db`` that lands in the root is not served.
ALLOWED_EXTENSIONS = frozenset({
    ".html", ".htm", ".css", ".js", ".mjs", ".json", ".map",
    ".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico",
    ".woff", ".woff2", ".ttf", ".wasm", ".txt", ".md",
})

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".map": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".wasm": "application/wasm",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/plain; charset=utf-8",
}


class Rejected(Exception):
    """Request refused before any file content was read."""

    def __init__(self, status: int, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


def content_type_for(path: Path) -> str:
    """Fixed-table content type; never guesses from file bytes."""
    return CONTENT_TYPES.get(
        path.suffix.lower(),
        mimetypes.guess_type(path.name)[0] or "application/octet-stream",
    )


def host_allowed(host_header: str | None) -> bool:
    """True when the ``Host`` header names a loopback host (any port)."""
    if not host_header:
        return False
    host = host_header.strip().lower()
    if host.startswith("["):  # [::1]:8080
        name, _, rest = host.partition("]")
        name = name + "]"
        if rest and not rest.startswith(":"):
            return False
        return name in LOCAL_HOSTNAMES
    name, sep, port = host.partition(":")
    if sep and not (port.isdigit() and 0 < int(port) < 65536):
        return False
    return name in LOCAL_HOSTNAMES


def origin_allowed(origin: str | None) -> bool:
    """True when the request carries no ``Origin`` or a loopback one."""
    if origin is None or origin == "":
        return True
    text = origin.strip().lower().rstrip("/")
    if text == "null":  # sandboxed iframe / opaque origin
        return False
    scheme, sep, rest = text.partition("://")
    if not sep:
        return False
    name, col, port = rest.partition(":")
    if col and not (port.isdigit() and 0 < int(port) < 65536):
        return False
    return f"{scheme}://{name}" in LOCAL_ORIGINS


def security_headers(origin: str | None = None) -> dict[str, str]:
    """Hardening headers attached to every response."""
    headers = {
        "Content-Security-Policy": CONTENT_SECURITY_POLICY,
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "Cross-Origin-Opener-Policy": "same-origin",
        "Cross-Origin-Resource-Policy": "same-origin",
        "Permissions-Policy": "geolocation=(), microphone=(), camera=(), usb=()",
        # CORS is deliberately absent for foreign origins; a localhost Origin
        # gets an echo of itself so the dashboard's own fetches work.
        "Vary": "Origin",
    }
    if origin and origin_allowed(origin):
        headers["Access-Control-Allow-Origin"] = origin
        headers["Access-Control-Allow-Methods"] = "GET, HEAD"
        headers["Access-Control-Allow-Headers"] = "Content-Type"
    return headers


def resolve_request(root: Path, raw_path: str) -> Path:
    """Map a URL path onto a real file inside ``root`` or raise ``Rejected``.

    Rejects traversal, absolute escapes, symlink escapes, dot-directories and
    extensions outside :data:`ALLOWED_EXTENSIONS`.  Directories resolve to
    their ``index.html``.
    """
    root = Path(root).resolve()
    path_only = urllib.parse.urlsplit(raw_path).path
    try:
        decoded = urllib.parse.unquote(path_only, errors="strict")
    except (UnicodeDecodeError, ValueError):
        raise Rejected(400, "bad_percent_encoding")
    if "\x00" in decoded:
        raise Rejected(400, "nul_byte_in_path")
    if not decoded.startswith("/"):
        raise Rejected(403, "path_must_be_absolute")
    # Strip the leading slash, collapse the rest as a POSIX relative path.
    relative = posixpath.normpath(decoded.lstrip("/")) if decoded.lstrip("/") else "."
    if relative.startswith("..") or posixpath.isabs(relative):
        raise Rejected(403, "path_traversal")
    parts = [p for p in relative.split("/") if p not in ("", ".")]
    if any(p.startswith(".") for p in parts):
        raise Rejected(404, "dot_path_hidden")  # .env / .git are never served
    if "\\" in relative:
        raise Rejected(403, "backslash_in_path")

    candidate = root.joinpath(*parts) if parts else root
    if candidate.is_dir():
        candidate = candidate / "index.html"
    try:
        resolved = candidate.resolve()
    except (OSError, RuntimeError):
        raise Rejected(404, "unresolvable")
    if resolved != root and root not in resolved.parents:
        raise Rejected(403, "outside_root")  # includes symlink escapes
    if resolved.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise Rejected(404, "extension_not_served")
    if not resolved.is_file():
        raise Rejected(404, "not_found")
    return resolved


def _etag_for(stat: os.stat_result) -> str:
    seed = f"{stat.st_mtime_ns}:{stat.st_size}".encode()
    return '"' + hashlib.sha256(seed).hexdigest()[:32] + '"'


class StaticHandler(BaseHTTPRequestHandler):
    """Read-only static file handler with the security posture above."""

    server: "StaticHTTPServer"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:  # keep test output clean
        pass

    # -- response helpers ---------------------------------------------------
    def _common_headers(self) -> dict[str, str]:
        return security_headers(self.headers.get("Origin"))

    def _send_plain(self, status: int, text: str, *, extra: dict[str, str] | None = None) -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for key, value in self._common_headers().items():
            self.send_header(key, value)
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _guard(self) -> bool:
        """Apply host/origin vetting; returns False when a response was sent."""
        try:
            if not host_allowed(self.headers.get("Host")):
                raise Rejected(421, "host_not_local")
            if not origin_allowed(self.headers.get("Origin")):
                raise Rejected(403, "cross_origin_denied")
        except Rejected as rej:
            self._send_plain(rej.status, f"{rej.reason}\n")
            return False
        return True

    # -- routing ------------------------------------------------------------
    def do_GET(self) -> None:
        if not self._guard():
            return
        try:
            target = resolve_request(self.server.root, self.path)
        except Rejected as rej:
            self._send_plain(rej.status, f"{rej.reason}\n")
            return

        stat = target.stat()
        etag = _etag_for(stat)
        last_modified = email.utils.formatdate(stat.st_mtime, usegmt=True)

        if self._not_modified(etag, stat.st_mtime):
            self.send_response(304)
            for key, value in self._common_headers().items():
                self.send_header(key, value)
            self.send_header("ETag", etag)
            self.send_header("Last-Modified", last_modified)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type_for(target))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("ETag", etag)
        self.send_header("Last-Modified", last_modified)
        self.send_header("Cache-Control", "no-cache")
        for key, value in self._common_headers().items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    do_HEAD = do_GET

    def _not_modified(self, etag: str, mtime: float) -> bool:
        inm = self.headers.get("If-None-Match")
        if inm:
            candidates = [c.strip() for c in inm.split(",")]
            return "*" in candidates or etag in candidates
        ims = self.headers.get("If-Modified-Since")
        if ims:
            try:
                when = email.utils.parsedate_to_datetime(ims)
            except (TypeError, ValueError):
                return False
            if when is None:
                return False
            return int(mtime) <= int(when.timestamp())
        return False

    def _reject_method(self) -> None:
        if not self._guard():
            return
        self._send_plain(405, "method_not_allowed\n", extra={"Allow": "GET, HEAD"})

    do_POST = _reject_method
    do_PUT = _reject_method
    do_PATCH = _reject_method
    do_DELETE = _reject_method
    do_OPTIONS = _reject_method
    do_TRACE = _reject_method


class StaticHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    #: Windows can otherwise turn our own request burst into an aborted
    #: connection (WSAECONNABORTED) while the listen backlog drains.
    request_queue_size = 64

    def __init__(self, server_address, root: Path, handler_class=StaticHandler):
        self.root = Path(root).resolve()
        super().__init__(server_address, handler_class)


def create_static_server(root: str | Path = DEFAULT_ROOT, host: str = DEFAULT_HOST,
                         port: int = 0) -> StaticHTTPServer:
    """Create (but do not start) a static server rooted at ``root``."""
    return StaticHTTPServer((host, port), Path(root))


def serve(root: str | Path = DEFAULT_ROOT, host: str = DEFAULT_HOST,
          port: int = DEFAULT_PORT) -> StaticHTTPServer:
    """Create and run the static server until interrupted."""
    server = create_static_server(root, host, port)
    bound_host, bound_port = server.server_address[:2]
    print(f"ATLAS dashboard on http://{bound_host}:{bound_port} "
          f"(serving {server.root}) - Ctrl+C to stop", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return server


# -- self-test ---------------------------------------------------------------

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


def _request(url: str, *, method: str = "GET",
             headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    opener = urllib.request.build_opener(_NoRedirect)
    req = urllib.request.Request(url, method=method, headers=headers or {})
    try:
        with opener.open(req, timeout=10) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def _selftest() -> int:
    import tempfile

    checks = 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        root = Path(tmpdir) / "dashboard"
        (root / "js").mkdir(parents=True)
        (root / "assets").mkdir()
        (root / "index.html").write_text(
            "<!doctype html><title>ATLAS</title><script src='/js/app.js'></script>",
            encoding="utf-8")
        (root / "js" / "app.js").write_text("export const ok = true;\n", encoding="utf-8")
        (root / "styles.css").write_text("body{background:#0b0016;color:#e8d5ff}\n", encoding="utf-8")
        (root / "assets" / "logo.svg").write_text(
            "<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8")
        # Files that must never be served, even though they sit in the root.
        (root / ".env").write_text("SECRET=hunter2\n", encoding="utf-8")
        (root / "server.py").write_text("print('source')\n", encoding="utf-8")
        (root / "models.db").write_bytes(b"SQLite format 3\x00")
        # Symlink (or plain file, on hosts without symlink rights) escaping root.
        outside = Path(tmpdir) / "outside.txt"
        outside.write_text("TOPSECRET\n", encoding="utf-8")
        escape = root / "escape.txt"
        try:
            os.symlink(outside, escape)
            symlinked = True
        except (OSError, NotImplementedError, AttributeError):
            symlinked = False

        server = create_static_server(root, "127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        host, port = server.server_address[:2]
        base = f"http://127.0.0.1:{port}"

        def check(label: str, condition: bool) -> None:
            nonlocal checks
            if not condition:
                raise AssertionError(f"FAILED: {label}")
            checks += 1

        try:
            # 1. index served with the strict CSP.
            status, headers, body = _request(base + "/")
            check("GET / is 200", status == 200)
            check("index body", b"<!doctype html>" in body)
            check("CSP header present", "Content-Security-Policy" in headers)
            csp = headers.get("Content-Security-Policy", "")
            check("CSP forbids inline/eval", "script-src 'self'" in csp
                  and "'unsafe-inline'" not in csp and "'unsafe-eval'" not in csp)
            check("CSP forbids framing", "frame-ancestors 'none'" in csp)
            check("nosniff present", headers.get("X-Content-Type-Options") == "nosniff")
            check("no ACAO for same-origin navigation", "Access-Control-Allow-Origin" not in headers)

            # 2. Content types come from the table.
            status, headers, _ = _request(base + "/styles.css")
            check("css content type", headers.get("Content-Type") == "text/css; charset=utf-8")
            status, headers, _ = _request(base + "/js/app.js")
            check("js content type", headers.get("Content-Type") == "text/javascript; charset=utf-8")
            status, headers, _ = _request(base + "/assets/logo.svg")
            check("svg content type", headers.get("Content-Type") == "image/svg+xml")

            # 3. Cross-origin abuse is blocked outright.
            status, headers, _ = _request(base + "/", headers={"Origin": "https://evil.example"})
            check("foreign origin is 403", status == 403)
            check("foreign origin gets no ACAO", "Access-Control-Allow-Origin" not in headers)
            status, headers, body = _request(base + "/", headers={"Origin": "https://evil.example"})
            check("foreign origin learns nothing", b"doctype" not in body)

            status, headers, _ = _request(base + "/", headers={"Origin": "http://localhost:9999"})
            check("localhost origin allowed", status == 200)
            check("localhost origin echoed",
                  headers.get("Access-Control-Allow-Origin") == "http://localhost:9999")
            check("Vary: Origin set", headers.get("Vary") == "Origin")

            status, _, _ = _request(base + "/", headers={"Origin": "null"})
            check("opaque origin is 403", status == 403)

            # 4. DNS-rebinding: a hostile Host header is refused.
            status, _, _ = _request(base + "/", headers={"Host": "evil.example"})
            check("foreign Host is 421", status == 421)
            status, _, _ = _request(base + "/", headers={"Host": f"localhost:{port}"})
            check("localhost Host allowed", status == 200)

            # 5. Path traversal and hidden/source files.
            for bad in ("/../outside.txt", "/%2e%2e/outside.txt", "/js/../../outside.txt",
                        "/.env", "/server.py", "/models.db"):
                status, _, body = _request(base + bad)
                check(f"{bad} refused", status in (403, 404))
                check(f"{bad} leaks nothing", b"TOPSECRET" not in body
                      and b"hunter2" not in body and b"SQLite" not in body)
            if symlinked:
                status, _, body = _request(base + "/escape.txt")
                check("symlink escape refused", status == 403)
                check("symlink escape leaks nothing", b"TOPSECRET" not in body)

            status, _, _ = _request(base + "/does-not-exist.html")
            check("missing file is 404", status == 404)

            # 6. Read-only methods.
            for method in ("POST", "PUT", "DELETE", "PATCH", "OPTIONS"):
                status, headers, _ = _request(base + "/", method=method)
                check(f"{method} is 405", status == 405)
                check(f"{method} advertises Allow", headers.get("Allow") == "GET, HEAD")

            # 7. HEAD returns headers but no body.
            status, headers, body = _request(base + "/index.html", method="HEAD")
            check("HEAD is 200", status == 200)
            check("HEAD has no body", body == b"")
            check("HEAD reports length", int(headers.get("Content-Length", "0")) > 0)

            # 8. Conditional requests.
            status, headers, _ = _request(base + "/index.html")
            etag = headers.get("ETag")
            check("ETag emitted", bool(etag) and etag.startswith('"'))
            status, headers, body = _request(base + "/index.html", headers={"If-None-Match": etag})
            check("matching ETag is 304", status == 304)
            check("304 has no body", body == b"")
            check("304 still carries CSP", "Content-Security-Policy" in headers)
            status, _, _ = _request(base + "/index.html", headers={"If-None-Match": '"nope"'})
            check("stale ETag is 200", status == 200)
            lastmod = headers.get("Last-Modified")
            status, _, _ = _request(base + "/index.html", headers={"If-Modified-Since": lastmod})
            check("Last-Modified honoured", status == 304)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        check("server stopped", not thread.is_alive())

    print(f"ATLAS-269 PASS: {checks} checks - strict CSP, localhost-only CORS/Host, "
          "no traversal, read-only.")
    print("STATIC_SERVER_CSP_OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ATLAS dashboard static server (ATLAS-269)")
    ap.add_argument("--root", default=str(DEFAULT_ROOT), help="asset root directory")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--selftest", action="store_true", help="run the built-in checks and exit")
    args = ap.parse_args(argv)
    if args.selftest:
        return _selftest()
    serve(args.root, args.host, args.port)
    return 0


__all__ = [
    "CONTENT_SECURITY_POLICY",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "DEFAULT_ROOT",
    "StaticHandler",
    "StaticHTTPServer",
    "content_type_for",
    "create_static_server",
    "host_allowed",
    "origin_allowed",
    "resolve_request",
    "security_headers",
    "serve",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
