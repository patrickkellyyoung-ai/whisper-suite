"""WHISP-677: local mock registry publish-and-install E2E test.

End-to-end over the real WHISP-663 registry client:
publish (local registry) -> HTTP search against a mock registry
server backed by the same registry directory -> archive download
with SHA-256 verification -> install (version-pinned) -> tamper
rejection.

Run: python tests/v10/test_whisp_677_registry_e2e.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.pkg.registry_client import (  # noqa: E402
    HttpRegistryClient, LocalRegistryClient,
)


def make_package(base: Path, dirname: str, files: dict) -> Path:
    pkg = base / dirname
    for rel, content in files.items():
        target = pkg / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return pkg


class MockRegistryServer:
    """HTTP front-end over a LocalRegistryClient (127.0.0.1, ephemeral port)."""

    def __init__(self, local: LocalRegistryClient):
        self.local = local

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send_json(self, payload, status=200):
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path == "/api/packages/search":
                    query = urllib.parse.parse_qs(parsed.query).get("q", [""])[0]
                    hits = local.search(query)
                    self._send_json({"packages": [asdict(h) for h in hits]})
                    return
                if parsed.path.startswith("/archives/"):
                    archive = local.archives_dir / Path(parsed.path).name
                    if archive.is_file():
                        body = archive.read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/gzip")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                self._send_json({"error": "not found"}, status=404)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()
        return False


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_publish_search_install_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        pkg = make_package(root / "src", "my_math", {
            "src/lib.wh": "fn add(a: i64, b: i64) -> i64 { return a + b }\n",
            "README.md": "# my_math\nFast math helpers.\n",
        })
        reg = LocalRegistryClient(root / "registry")
        manifest = reg.publish(pkg, name="my_math", version="1.0.0",
                               description="Fast math helpers")
        assert manifest.sha256 and manifest.archive_name == "my_math-1.0.0.tar.gz"

        dest = reg.install("my_math", root / "project" / "deps")
        assert (dest / "src" / "lib.wh").read_text(encoding="utf-8").startswith("fn add")
        assert (dest / "README.md").is_file()
        assert dest.name == "my_math"


def test_http_search_over_mock_registry():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        pkg = make_package(root / "src", "my_math",
                           {"src/lib.wh": "fn add(a: i64, b: i64) -> i64 { return a + b }\n"})
        reg = LocalRegistryClient(root / "registry")
        published = reg.publish(pkg, name="my_math", version="1.0.0",
                                description="Fast math helpers")
        with MockRegistryServer(reg) as server:
            http = HttpRegistryClient(server.url)
            hits = http.search("math")
            assert len(hits) == 1 and hits[0].name == "my_math"
            assert hits[0].sha256 == published.sha256
            assert http.search("nomatchxyz") == []
            # archive download endpoint serves byte-identical, hash-verified bytes
            with urllib.request.urlopen(
                    f"{server.url}/archives/{published.archive_name}", timeout=10) as resp:
                blob = resp.read()
            assert hashlib.sha256(blob).hexdigest() == published.sha256
            assert blob == (reg.archives_dir / published.archive_name).read_bytes()
            # unknown archive -> 404 JSON
            try:
                urllib.request.urlopen(f"{server.url}/archives/nope.tar.gz", timeout=10)
            except urllib.error.HTTPError as e:
                assert e.code == 404
            else:
                raise AssertionError("expected 404 for unknown archive")


def test_version_pinned_install():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        reg = LocalRegistryClient(root / "registry")
        for version, marker in (("1.0.0", "v1"), ("2.0.0", "v2")):
            pkg = make_package(root / "src", "verpkg",
                               {"src/lib.wh": f"fn mark() -> str {{ return \"{marker}\" }}\n"})
            reg.publish(pkg, name="verpkg", version=version, description="versioned")
        latest = reg.install("verpkg", root / "deps")
        assert "v2" in (latest / "src" / "lib.wh").read_text(encoding="utf-8")
        pinned = reg.install("verpkg", root / "deps2", version="1.0.0")
        assert "v1" in (pinned / "src" / "lib.wh").read_text(encoding="utf-8")
        # search reports the latest version
        hits = reg.search("verpkg")
        assert len(hits) == 1 and hits[0].version == "2.0.0"


def test_tampered_archive_rejected_on_install():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        pkg = make_package(root / "src", "safepkg", {"src/lib.wh": "fn f() -> i64 { return 1 }\n"})
        reg = LocalRegistryClient(root / "registry")
        manifest = reg.publish(pkg, name="safepkg", version="1.0.0")
        archive = reg.archives_dir / manifest.archive_name
        blob = bytearray(archive.read_bytes())
        blob[len(blob) // 2] ^= 0xFF
        archive.write_bytes(bytes(blob))
        try:
            reg.install("safepkg", root / "deps")
        except ValueError as e:
            assert "SHA-256 mismatch" in str(e)
        else:
            raise AssertionError("expected SHA-256 mismatch on tampered archive")


def test_install_missing_package_and_version():
    with tempfile.TemporaryDirectory() as td:
        reg = LocalRegistryClient(Path(td) / "registry")
        for fn in (lambda: reg.install("ghost", Path(td) / "d"),
                   lambda: reg.install("ghost", Path(td) / "d", version="9.9.9")):
            try:
                fn()
            except KeyError:
                pass
            else:
                raise AssertionError("expected KeyError")


def test_publish_reads_whisper_pkg_json_metadata():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        pkg = make_package(root / "src", "meta_pkg", {
            "whisper_pkg.json": json.dumps(
                {"name": "meta-lib", "version": "3.2.1", "description": "from meta"}),
            "src/lib.wh": "fn f() -> i64 { return 3 }\n",
        })
        reg = LocalRegistryClient(root / "registry")
        manifest = reg.publish(pkg)  # name/version/description from whisper_pkg.json
        assert (manifest.name, manifest.version) == ("meta-lib", "3.2.1")
        assert manifest.archive_name == "meta-lib-3.2.1.tar.gz"
        hits = reg.search("from meta")
        assert len(hits) == 1 and hits[0].name == "meta-lib"


def test_search_empty_query_lists_all_latest():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        reg = LocalRegistryClient(root / "registry")
        for name in ("alpha", "beta"):
            pkg = make_package(root / "src", name, {"src/lib.wh": "fn f() -> i64 { return 0 }\n"})
            reg.publish(pkg, name=name, version="1.0.0")
        hits = reg.search("")
        assert [h.name for h in hits] == ["alpha", "beta"]


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-677 PASS: registry E2E ({len(tests)} tests) - publish/search/install over mock HTTP")
    print("WHISP677_REGISTRY_E2E_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
