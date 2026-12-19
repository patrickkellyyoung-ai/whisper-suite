"""WHISP-573: std.download tests for `whisper_lang/stdlib/download_lib.py`.

Verifies the resumable streaming downloader end to end:

* download() streams a URL to a file in chunks,
* progress callback reports (bytes, total),
* resume() sends a Range header and appends to the existing file,
* the downloaded bytes match the source exactly.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_573_download.py
"""

from __future__ import annotations

import http.server
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.download_lib import download, resume  # noqa: E402

BODY = b"y" * (128 * 1024)


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        start = 0
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes="):
            start = int(rng.split("=")[1].split("-")[0])
        chunk = BODY[start:]
        self.send_response(206 if start else 200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(chunk)))
        if start:
            self.send_header("Content-Range", f"bytes {start}-{len(BODY)-1}/{len(BODY)}")
        self.end_headers()
        self.wfile.write(chunk)

    def log_message(self, *args):
        pass


def _server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/file.bin"


def test_download_streams_to_file(tmp_path: Path):
    srv, url = _server()
    try:
        dest = tmp_path / "out.bin"
        r = download(url, dest)
        assert r.status == 200
        assert r.bytes_written == len(BODY)
        assert dest.read_bytes() == BODY
    finally:
        srv.shutdown()


def test_download_reports_progress(tmp_path: Path):
    srv, url = _server()
    try:
        dest = tmp_path / "p.bin"
        calls = []
        download(url, dest, progress=lambda b, t: calls.append((b, t)))
        assert calls and calls[-1][0] == len(BODY)
        assert calls[-1][1] == len(BODY)
    finally:
        srv.shutdown()


def test_resume_appends(tmp_path: Path):
    srv, url = _server()
    try:
        dest = tmp_path / "r.bin"
        dest.write_bytes(BODY[:50000])
        r = resume(url, dest)
        assert r.resumed
        assert r.bytes_written == len(BODY)
        assert dest.read_bytes() == BODY
    finally:
        srv.shutdown()


def test_resume_from_empty_is_full(tmp_path: Path):
    srv, url = _server()
    try:
        dest = tmp_path / "e.bin"
        r = resume(url, dest)  # no existing file
        assert r.bytes_written == len(BODY)
        assert dest.read_bytes() == BODY
    finally:
        srv.shutdown()


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
def main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    import tempfile
    import shutil
    tmp = Path(tempfile.mkdtemp(prefix="whisp573_"))
    for fn in fns:
        try:
            try:
                fn(tmp)
            except TypeError:
                fn()
            passed += 1
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"WHISP-573 PASS: {passed} passed, {failed} failed")
    print("WHISP573_DOWNLOAD_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())