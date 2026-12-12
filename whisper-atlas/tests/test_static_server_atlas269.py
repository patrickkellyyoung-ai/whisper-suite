"""ATLAS-269 acceptance test: static dashboard server + CSP / localhost-only CORS.

Drives a real ``StaticHTTPServer`` over TCP (no mocks) and asserts that the
server is safe against the abuse patterns the ticket calls out:

* strict CSP with no inline/eval escape hatch on every response, including
  304 and error responses;
* cross-origin abuse blocked: foreign ``Origin`` -> 403 with no ACAO, foreign
  ``Host`` -> 421, cross-origin preflight (``OPTIONS``) -> 405;
* no path traversal, no dot-files, no source/db files, no symlink escape;
* read-only, correct content types and lengths, working ETag/304;
* concurrency: parallel readers all get byte-identical assets.

Run: ``python tests/test_static_server_atlas269.py``
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.api.static import (  # noqa: E402
    CONTENT_SECURITY_POLICY,
    create_static_server,
    host_allowed,
    origin_allowed,
)

PASSED = 0
FAILED: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    global PASSED
    if condition:
        PASSED += 1
    else:
        FAILED.append(f"{label}{(' -> ' + detail) if detail else ''}")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request(base: str, path: str, *, method: str = "GET",
            headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
    opener = urllib.request.build_opener(_NoRedirect)
    req = urllib.request.Request(base + path, method=method, headers=headers or {})
    try:
        with opener.open(req, timeout=15) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def build_fixture(root: Path) -> None:
    (root / "js").mkdir(parents=True)
    (root / "img").mkdir()
    (root / "index.html").write_text(
        "<!doctype html><html><head><link rel=stylesheet href='/app.css'></head>"
        "<body><div id=app></div><script src='/js/app.js' type='module'></script></body></html>",
        encoding="utf-8")
    (root / "app.css").write_text(
        ":root{--bg:#0b0016;--fg:#e8d5ff}\nbody{background:var(--bg);color:var(--fg)}\n",
        encoding="utf-8")
    (root / "js" / "app.js").write_text(
        "export function boot(){ return fetch('/api/health').then(r=>r.json()); }\n",
        encoding="utf-8")
    (root / "img" / "logo.svg").write_text(
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 8 8'><rect width='8' height='8'/></svg>",
        encoding="utf-8")
    # 256 KiB binary-ish payload to exercise length/integrity on a real asset.
    (root / "img" / "atlas.png").write_bytes(bytes(range(256)) * 1024)
    # Things living beside the assets that must never be reachable.
    (root / ".env").write_text("ATLAS_SECRET=do-not-serve\n", encoding="utf-8")
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (root / "loader.py").write_text("print('internals')\n", encoding="utf-8")
    (root / "registry.db").write_bytes(b"SQLite format 3\x00")


def csp_is_strict(policy: str) -> bool:
    lowered = policy.lower()
    if "'unsafe-eval'" in lowered or "unsafe-inline" in lowered:
        return False
    required = [
        "default-src 'self'",
        "script-src 'self'",
        "object-src 'none'",
        "frame-ancestors 'none'",
        "base-uri 'none'",
        "form-action 'none'",
        "connect-src 'self'",
    ]
    return all(token in lowered for token in required)


def main() -> int:
    check("CSP constant has no inline/eval", csp_is_strict(CONTENT_SECURITY_POLICY),
          CONTENT_SECURITY_POLICY)

    # -- header predicate unit checks --------------------------------------
    check("host: 127.0.0.1:8080 ok", host_allowed("127.0.0.1:8080"))
    check("host: localhost ok", host_allowed("localhost"))
    check("host: [::1]:9000 ok", host_allowed("[::1]:9000"))
    check("host: evil.example refused", not host_allowed("evil.example"))
    check("host: 127.0.0.1.evil.example refused", not host_allowed("127.0.0.1.evil.example"))
    check("host: missing refused", not host_allowed(None))
    check("host: bad port refused", not host_allowed("localhost:99999"))
    check("origin: none ok", origin_allowed(None))
    check("origin: localhost port ok", origin_allowed("http://localhost:5173"))
    check("origin: 127.0.0.1 ok", origin_allowed("http://127.0.0.1:8080"))
    check("origin: foreign refused", not origin_allowed("https://evil.example"))
    check("origin: null refused", not origin_allowed("null"))
    check("origin: scheme-relative refused", not origin_allowed("//evil.example"))

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tmp = Path(tmpdir)
        root = tmp / "dashboard"
        root.mkdir()
        build_fixture(root)
        outside = tmp / "outside_secret.txt"
        outside.write_text("OUTSIDE-SECRET\n", encoding="utf-8")
        try:
            os.symlink(outside, root / "leak.txt")
            have_symlink = True
        except (OSError, NotImplementedError, AttributeError):
            have_symlink = False

        server = create_static_server(root, "127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        _, port = server.server_address[:2]
        base = f"http://127.0.0.1:{port}"
        try:
            # -- 1. every successful response carries the strict CSP --------
            for path in ("/", "/index.html", "/app.css", "/js/app.js", "/img/logo.svg"):
                status, headers, body = request(base, path)
                check(f"{path} 200", status == 200, str(status))
                check(f"{path} CSP strict", csp_is_strict(headers.get("Content-Security-Policy", "")))
                check(f"{path} nosniff", headers.get("X-Content-Type-Options") == "nosniff")
                check(f"{path} no framing", headers.get("X-Frame-Options") == "DENY")
                check(f"{path} no ACAO", "Access-Control-Allow-Origin" not in headers)
                check(f"{path} length matches body",
                      int(headers.get("Content-Length", "-1")) == len(body))

            # -- 2. error responses are hardened too ------------------------
            for path, expect in (("/nope.html", 404), ("/.env", 404), ("/loader.py", 404)):
                status, headers, body = request(base, path)
                check(f"{path} -> {expect}", status == expect, str(status))
                check(f"{path} error CSP strict",
                      csp_is_strict(headers.get("Content-Security-Policy", "")))
                check(f"{path} error leaks nothing",
                      b"do-not-serve" not in body and b"internals" not in body)

            # -- 3. cross-origin abuse -------------------------------------
            for origin in ("https://evil.example", "http://evil.example:80",
                           "https://127.0.0.1.evil.example", "null"):
                status, headers, body = request(base, "/", headers={"Origin": origin})
                check(f"origin {origin} blocked", status == 403, str(status))
                check(f"origin {origin} no ACAO", "Access-Control-Allow-Origin" not in headers)
                check(f"origin {origin} no body leak", b"doctype" not in body)

            status, headers, _ = request(base, "/", headers={"Origin": "http://localhost:5173"})
            check("local origin allowed", status == 200, str(status))
            check("local origin echoed",
                  headers.get("Access-Control-Allow-Origin") == "http://localhost:5173")
            check("credentials not granted",
                  "Access-Control-Allow-Credentials" not in headers)

            status, headers, _ = request(base, "/js/app.js", method="OPTIONS",
                                         headers={"Origin": "https://evil.example"})
            check("preflight from foreign origin refused", status in (403, 405), str(status))
            check("refused preflight sends no ACAO",
                  "Access-Control-Allow-Origin" not in headers)

            # -- 4. DNS rebinding: hostile Host header ----------------------
            status, _, _ = request(base, "/", headers={"Host": "evil.example"})
            check("foreign Host rejected", status == 421, str(status))
            status, _, _ = request(base, "/", headers={"Host": f"localhost:{port}"})
            check("localhost Host accepted", status == 200, str(status))

            # -- 5. traversal / hidden / source files ----------------------
            probes = ["/../outside_secret.txt", "/%2e%2e/outside_secret.txt",
                      "/js/../../outside_secret.txt", "/./../outside_secret.txt",
                      "/.env", "/.git/config", "/loader.py", "/registry.db"]
            if have_symlink:
                probes.append("/leak.txt")
            for probe in probes:
                status, _, body = request(base, probe)
                check(f"{probe} refused", status in (403, 404), str(status))
                check(f"{probe} leaks nothing",
                      b"OUTSIDE-SECRET" not in body and b"do-not-serve" not in body
                      and b"internals" not in body and b"SQLite" not in body)

            # -- 6. read-only ---------------------------------------------
            for method in ("POST", "PUT", "PATCH", "DELETE", "TRACE"):
                status, headers, _ = request(base, "/", method=method)
                check(f"{method} 405", status == 405, str(status))
                check(f"{method} Allow GET, HEAD", headers.get("Allow") == "GET, HEAD")

            # -- 7. binary asset integrity + length -----------------------
            status, headers, body = request(base, "/img/atlas.png")
            check("png 200", status == 200)
            check("png content type", headers.get("Content-Type") == "image/png")
            check("png byte length", len(body) == 256 * 1024, str(len(body)))
            check("png bytes intact", body[:4] == bytes(range(4))
                  and body[-4:] == bytes(range(252, 256)))

            # -- 8. HEAD + conditional ------------------------------------
            status, headers, body = request(base, "/img/atlas.png", method="HEAD")
            check("HEAD 200", status == 200)
            check("HEAD empty body", body == b"")
            check("HEAD length advertised",
                  headers.get("Content-Length") == str(256 * 1024))

            status, headers, _ = request(base, "/app.css")
            etag = headers.get("ETag", "")
            check("ETag present", etag.startswith('"') and etag.endswith('"'))
            status, headers, _ = request(base, "/app.css", headers={"If-None-Match": etag})
            check("If-None-Match 304", status == 304, str(status))
            check("304 keeps CSP", csp_is_strict(headers.get("Content-Security-Policy", "")))
            check("304 no ACAO leak", "Access-Control-Allow-Origin" not in headers)
            _, fresh, _ = request(base, "/app.css")
            lastmod = fresh.get("Last-Modified")
            check("Last-Modified present", bool(lastmod))
            status, _, _ = request(base, "/app.css", headers={"If-Modified-Since": lastmod})
            check("If-Modified-Since 304", status == 304, str(status))

            # -- 9. no directory listing ----------------------------------
            status, _, body = request(base, "/js")
            check("dir without index is 404", status == 404, str(status))
            check("dir listing not exposed", b"app.js" not in body)
            status, _, _ = request(base, "/js/")
            check("dir-with-slash without index is 404", status == 404)

            # -- 10. concurrency: identical bytes under parallel load -----
            def fetch_one(_: int) -> tuple[int, bytes]:
                s, _, b = request(base, "/img/atlas.png")
                return s, b

            with ThreadPoolExecutor(max_workers=12) as pool:
                results = list(pool.map(fetch_one, range(24)))
            check("parallel all 200", all(s == 200 for s, _ in results))
            check("parallel bodies identical",
                  len({b for _, b in results}) == 1)
            check("parallel body correct", results[0][1] == bytes(range(256)) * 1024)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

        check("server shut down", not thread.is_alive())

    if FAILED:
        print(f"ATLAS-269 FAIL: {len(FAILED)} of {PASSED + len(FAILED)} checks failed")
        for item in FAILED:
            print(f"  - {item}")
        return 1
    print(f"ATLAS-269 PASS: {PASSED} checks - static dashboard served with strict CSP, "
          "localhost-only CORS/Host, no traversal, read-only.")
    print("STATIC_SERVER_CSP_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
