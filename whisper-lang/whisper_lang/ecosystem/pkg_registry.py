"""WHISP2-125-R2: Local & self-hosted `.wh` package registry server (`wh-registry`).

Self-hosted, stdlib-only HTTP registry server for `.wh` packages,
compatible with the existing registry client surface (WHISP-663):

* File-backed store (``index.json`` + ``archives/``), the same layout
  as ``whisper_lang.pkg.registry_client.LocalRegistryClient``.
* Wire API (matching ``HttpRegistryClient``'s search endpoint plus
  publish/get/download extensions):
  - ``GET /api/packages/search?q=<query>`` -> ``{"packages": [...]}``
  - ``GET /api/packages/<name>`` -> latest manifest (404 when unknown)
  - ``GET /api/packages/<name>/<version>`` -> pinned manifest (404 when unknown)
  - ``GET /api/packages/<name>/download?version=<v>`` -> archive bytes
  - ``POST /api/packages/publish`` (JSON body with base64 ``archive``)
* Store operations: ``publish_from_dir`` (tar.gz the package, pin SHA-256),
  ``search``, ``get``, ``download``, ``install`` (verified extraction).
* Validation: package names must match ``[a-z][a-z0-9_-]*``; versions must
  be ``MAJOR.MINOR.PATCH[-pre][+build]`` (strict semver core).

Run as a server: ``python pkg_registry.py --registry-dir <dir> [--host H] [--port N]``
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import tarfile
import tempfile
import urllib.parse
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional

__all__ = [
    "PackageManifest", "RegistryStore", "RegistryHTTPServer",
    "create_registry_server", "main",
]

_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]*$")
_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$")


class RegistryError(ValueError):
    pass


def validate_name(name: str) -> str:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise RegistryError(f"invalid package name {name!r}")
    return name


def validate_version(version: str) -> str:
    if not isinstance(version, str) or not _VERSION_RE.match(version.strip()):
        raise RegistryError(f"invalid version {version!r} (expected MAJOR.MINOR.PATCH[-pre][+build])")
    return version.strip()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class PackageManifest:
    name: str
    version: str
    description: str = ""
    sha256: str = ""
    archive_name: str = ""


def manifest_to_dict(m: PackageManifest) -> dict:
    return asdict(m)


class RegistryStore:
    """File-backed registry store (index.json + archives/)."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.archives_dir = self.root / "archives"
        self.index_path = self.root / "index.json"
        self.archives_dir.mkdir(parents=True, exist_ok=True)
        if not self.index_path.exists():
            self.index_path.write_text("{}", encoding="utf-8")
        self._index: Dict[str, Dict[str, dict]] = self._load_index()

    # -- persistence -----------------------------------------------------
    def _load_index(self) -> Dict[str, Dict[str, dict]]:
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_index(self) -> None:
        self.index_path.write_text(json.dumps(self._index, indent=2), encoding="utf-8")

    # -- publishing ------------------------------------------------------
    def publish_from_dir(self, package_dir: str | Path, name: Optional[str] = None,
                         version: str = "0.1.0", description: str = "") -> PackageManifest:
        validate_name(name or Path(package_dir).resolve().name)
        validate_version(version)
        pkg_root = Path(package_dir).resolve()
        meta_file = pkg_root / "whisper_pkg.json"
        if meta_file.is_file():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            name = name or meta.get("name") or pkg_root.name
            version = version or meta.get("version", version)
            description = description or meta.get("description", "")
        validate_name(name)
        validate_version(version)

        archive_name = f"{name}-{version}.tar.gz"
        archive_path = self.archives_dir / archive_name
        with tarfile.open(archive_path, "w:gz") as tar:
            for item in sorted(pkg_root.rglob("*")):
                if item.is_file():
                    tar.add(item, arcname=item.relative_to(pkg_root).as_posix())
        digest = _sha256_file(archive_path)
        manifest = PackageManifest(
            name=name, version=version, description=description,
            sha256=digest, archive_name=archive_name,
        )
        self._index.setdefault(name, {})[version] = manifest_to_dict(manifest)
        self._save_index()
        return manifest

    def publish_bytes(self, name: str, version: str, description: str,
                      archive: bytes) -> PackageManifest:
        validate_name(name)
        validate_version(version)
        archive_name = f"{name}-{version}.tar.gz"
        archive_path = self.archives_dir / archive_name
        archive_path.write_bytes(archive)
        digest = _sha256_file(archive_path)
        manifest = PackageManifest(
            name=name, version=version, description=description,
            sha256=digest, archive_name=archive_name,
        )
        self._index.setdefault(name, {})[version] = manifest_to_dict(manifest)
        self._save_index()
        return manifest

    # -- queries -----------------------------------------------------------
    def search(self, query: str) -> List[PackageManifest]:
        q = (query or "").strip().lower()
        results: List[PackageManifest] = []
        for pkg_name in sorted(self._index):
            versions = self._index[pkg_name]
            if not versions:
                continue
            latest_ver = sorted(versions.keys())[-1]
            entry = versions[latest_ver]
            if not q or q in pkg_name.lower() or q in str(entry.get("description", "")).lower():
                results.append(PackageManifest(**entry))
        return results

    def list_names(self) -> List[str]:
        return sorted(self._index)

    def get(self, name: str, version: Optional[str] = None) -> PackageManifest:
        versions = self._index.get(name)
        if not versions:
            raise KeyError(f"Package {name!r} not found in registry")
        ver = version if version is not None else sorted(versions.keys())[-1]
        if ver not in versions:
            raise KeyError(f"Version {ver!r} not found for package {name!r}")
        return PackageManifest(**versions[ver])

    def download(self, name: str, version: Optional[str] = None) -> bytes:
        manifest = self.get(name, version)
        return (self.archives_dir / manifest.archive_name).read_bytes()

    def install(self, name: str, dest_dir: str | Path,
                version: Optional[str] = None) -> Path:
        manifest = self.get(name, version)
        archive_path = self.archives_dir / manifest.archive_name
        if not archive_path.is_file():
            raise FileNotFoundError(f"Archive missing: {archive_path}")
        actual = _sha256_file(archive_path)
        if actual != manifest.sha256:
            raise ValueError(
                f"SHA-256 mismatch for {name}@{manifest.version}: "
                f"expected {manifest.sha256}, got {actual}"
            )
        target_dir = Path(dest_dir).resolve() / name
        target_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(target_dir, filter="data")
        return target_dir


# --- HTTP layer -----------------------------------------------------------

class RegistryRequestHandler(BaseHTTPRequestHandler):
    server_version = "wh-registry/1.0"

    def log_message(self, fmt, *args):  # silence request logging
        pass

    def _send_json(self, status: int, obj) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, status: int, data: bytes, content_type: str = "application/octet-stream") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        query = urllib.parse.parse_qs(parsed.query)
        store: RegistryStore = self.server.store
        if parts == ["api", "packages", "search"]:
            q = (query.get("q", [""])[0] or "")
            return self._send_json(200, {"packages": [manifest_to_dict(m) for m in store.search(q)]})
        if len(parts) == 4 and parts[0] == "api" and parts[1] == "packages" and parts[3] == "download":
            name = parts[2]
            version = query.get("version", [None])[0]
            try:
                manifest = store.get(name, version)
            except KeyError:
                return self._send_json(404, {"error": f"package {name!r} not found"})
            data = store.download(name, version)
            return self._send_bytes(200, data)
        if len(parts) == 3 and parts[0] == "api" and parts[1] == "packages":
            name = parts[2]
            version = query.get("version", [None])[0]
            try:
                manifest = store.get(name, version)
            except KeyError:
                return self._send_json(404, {"error": f"package {name!r} not found"})
            return self._send_json(200, manifest_to_dict(manifest))
        if len(parts) == 4 and parts[0] == "api" and parts[1] == "packages":
            name, version = parts[2], parts[3]
            try:
                manifest = store.get(name, version)
            except KeyError:
                return self._send_json(404, {"error": f"package {name}@{version} not found"})
            return self._send_json(200, manifest_to_dict(manifest))
        return self._send_json(404, {"error": "not found"})

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/packages/publish":
            return self._send_json(404, {"error": "not found"})
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        try:
            archive = base64.b64decode(payload["archive"])
            name = payload["name"]
            version = payload["version"]
            manifest = self.server.store.publish_bytes(
                name, version, payload.get("description", ""), archive)
        except (KeyError, ValueError) as exc:
            return self._send_json(400, {"error": str(exc)})
        return self._send_json(200, manifest_to_dict(manifest))


class RegistryHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, store: RegistryStore, address: tuple):
        self.store = store
        super().__init__(address, RegistryRequestHandler)


def create_registry_server(store: Optional[RegistryStore] = None,
                           host: str = "127.0.0.1", port: int = 0) -> RegistryHTTPServer:
    if store is None:
        store = RegistryStore(Path(tempfile.gettempdir()) / "wh-registry")
    server = RegistryHTTPServer(store, (host, port))
    return server


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="wh-registry")
    parser.add_argument("--registry-dir", default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args(argv)
    store = RegistryStore(args.registry_dir) if args.registry_dir else RegistryStore(tempfile.gettempdir() / "wh-registry")
    server = create_registry_server(store, host=args.host, port=args.port)
    host, port = server.server_address[:2]
    print(f"wh-registry listening on {host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
