"""WHISP2-125-R2 acceptance: self-hosted `.wh` package registry server.

Run: python tests/test_whisp_125_registry_server.py
"""
from __future__ import annotations

import base64
import importlib.util
import io
import json
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOD_PATH = ROOT / "whisper_lang" / "ecosystem" / "pkg_registry.py"
_spec = importlib.util.spec_from_file_location("pkg_registry_under_test", MOD_PATH)
pkg_registry = importlib.util.module_from_spec(_spec)
sys.modules["pkg_registry_under_test"] = pkg_registry
_spec.loader.exec_module(pkg_registry)

RegistryStore = pkg_registry.RegistryStore
RegistryRequestHandler = pkg_registry.RegistryRequestHandler
create_registry_server = pkg_registry.create_registry_server


def make_pkg_dir(base: Path, files: dict) -> Path:
    pkg = base / "my_math"
    for arcname, content in files.items():
        p = pkg / arcname
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    return pkg


def make_archive_bytes(files: dict) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for arcname, data in files.items():
            if isinstance(data, str):
                data = data.encode("utf-8")
            info = tarfile.TarInfo(arcname)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_name_and_version_validation():
    for bad in ("Math", "1bad", "", None, 5):
        try:
            pkg_registry.validate_name(bad)
        except pkg_registry.RegistryError:
            pass
        else:
            raise AssertionError(f"expected RegistryError for name {bad!r}")
    for bad in ("1.2", "1.2.x", "", None, "latest"):
        try:
            pkg_registry.validate_version(bad)
        except pkg_registry.RegistryError:
            pass
        else:
            raise AssertionError(f"expected RegistryError for version {bad!r}")
    assert pkg_registry.validate_version("1.2.0-rc.1+build.5") == "1.2.0-rc.1+build.5"


def test_store_publish_search_get():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        store = RegistryStore(Path(td) / "reg")
        pkg = make_pkg_dir(Path(td), {"src/lib.wh": "fn add(a: i64, b: i64) -> i64 { return a + b }\n"})
        manifest = store.publish_from_dir(pkg, name="math_utils", version="1.2.0", description="math helpers")
        assert manifest.name == "math_utils"
        assert manifest.version == "1.2.0"
        assert len(manifest.sha256) == 64
        hits = store.search("math")
        assert len(hits) == 1 and hits[0].name == "math_utils"
        assert store.search("nope") == []
        assert len(store.search("")) == 1
        latest = store.get("math_utils")
        assert latest.version == "1.2.0"
        pinned = store.get("math_utils", "1.2.0")
        assert pinned.version == "1.2.0"
        try:
            store.get("missing_pkg")
        except KeyError:
            pass
        else:
            raise AssertionError("expected KeyError for missing package")
        # republish overwrites the same version deterministically
        again = store.publish_from_dir(pkg, name="math_utils", version="1.2.0", description="math helpers")
        assert again.version == "1.2.0"


def test_store_download_install():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        store = RegistryStore(base / "reg")
        pkg = make_pkg_dir(base, {"src/lib.wh": "fn add(a: i64, b: i64) -> i64 { return a + b }\n"})
        store.publish_from_dir(pkg, name="math_utils", version="1.2.0")
        data = store.download("math_utils")
        assert len(data) > 0
        target = store.install("math_utils", base / "deps")
        lib = target / "src" / "lib.wh"
        assert lib.is_file() and "fn add" in lib.read_text(encoding="utf-8")
        # tamper with the archive -> install must refuse
        archive_path = store.archives_dir / store.get("math_utils").archive_name
        archive_path.write_bytes(b"corrupted")
        try:
            store.install("math_utils", base / "deps2")
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError on tampered archive")


def _http_get_json(url: str):
    with urllib.request.urlopen(url, timeout=10) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _http_get(url: str):
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_http_endpoints():
    import tempfile
    import threading
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        store = RegistryStore(base / "reg")
        pkg = make_pkg_dir(base, {"src/lib.wh": "fn add(a: i64, b: i64) -> i64 { return a + b }\n"})
        store.publish_from_dir(pkg, name="math_utils", version="1.2.0", description="math helpers")
        server = create_registry_server(store, host="127.0.0.1", port=0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        host, port = server.server_address[:2]
        try:
            url = f"http://{host}:{port}"
            payload = _http_get_json(f"{url}/api/packages/search?q=math")
            assert len(payload["packages"]) == 1
            assert payload["packages"][0]["name"] == "math_utils"
            manifest = _http_get_json(f"{url}/api/packages/math_utils")
            assert manifest["version"] == "1.2.0"
            pinned = _http_get_json(f"{url}/api/packages/math_utils/1.2.0")
            assert pinned["name"] == "math_utils"
            status, data = _http_get(f"{url}/api/packages/math_utils/download")
            assert status == 200 and len(data) > 0
            status, body = _http_get(f"{url}/api/packages/nope")
            assert status == 404
        finally:
            server.shutdown()
            server.server_close()


def test_http_publish():
    import tempfile
    import threading
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        store = RegistryStore(base / "reg")
        server = create_registry_server(store, host="127.0.0.1", port=0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        host, port = server.server_address[:2]
        files = {"src/lib.wh": "fn sub(a: i64, b: i64) -> i64 { return a - b }\n"}
        archive = base64.b64encode(make_archive_bytes(files)).decode("ascii")
        body = json.dumps({"name": "sub_utils", "version": "0.3.1",
                           "description": "subtraction helpers", "archive": archive}).encode("utf-8")
        req = urllib.request.Request(
            f"http://{host}:{port}/api/packages/publish", data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=10) as resp:
            manifest = json.loads(resp.read().decode("utf-8"))
        assert manifest["name"] == "sub_utils"
        assert manifest["version"] == "0.3.1"
        hits = store.search("sub")
        assert len(hits) == 1
        status, data = _http_get(f"http://{host}:{port}/api/packages/sub_utils/download")
        assert status == 200 and len(data) > 0
        server.shutdown()
        server.server_close()


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP2_125 PASS: registry server ({len(tests)} tests)")
    print("WHISP2_125R2_REGISTRY_SERVER_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
