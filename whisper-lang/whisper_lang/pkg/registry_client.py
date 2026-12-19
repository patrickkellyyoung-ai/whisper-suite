"""Local & HTTP package registry client (`whisper pkg publish/install/search`) (WHISP-663)."""
from __future__ import annotations

import hashlib
import json
import tarfile
import tempfile
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class PackageManifest:
    """Metadata for a published Whisper (.wh) package."""

    name: str
    version: str
    description: str = ""
    entry: str = "src/lib.wh"
    sha256: str = ""
    archive_name: str = ""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class LocalRegistryClient:
    """File-system backed Whisper package registry (`publish`, `search`, `install`)."""

    def __init__(self, registry_dir: str | Path) -> None:
        self.registry_dir = Path(registry_dir).resolve()
        self.archives_dir = self.registry_dir / "archives"
        self.index_path = self.registry_dir / "index.json"
        self.archives_dir.mkdir(parents=True, exist_ok=True)
        if not self.index_path.exists():
            self.index_path.write_text("{}", encoding="utf-8")

    def _load_index(self) -> Dict[str, Dict[str, dict]]:
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def _save_index(self, index: Dict[str, Dict[str, dict]]) -> None:
        self.index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")

    def publish(
        self,
        package_dir: str | Path,
        name: Optional[str] = None,
        version: str = "0.1.0",
        description: str = "",
    ) -> PackageManifest:
        pkg_root = Path(package_dir).resolve()
        meta_file = pkg_root / "whisper_pkg.json"
        if meta_file.is_file():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            name = name or meta.get("name")
            version = meta.get("version", version)
            description = meta.get("description", description)

        pkg_name = name or pkg_root.name
        archive_name = f"{pkg_name}-{version}.tar.gz"
        archive_path = self.archives_dir / archive_name

        with tarfile.open(archive_path, "w:gz") as tar:
            for item in sorted(pkg_root.rglob("*")):
                if item.is_file():
                    tar.add(item, arcname=item.relative_to(pkg_root).as_posix())

        digest = _sha256_file(archive_path)
        manifest = PackageManifest(
            name=pkg_name,
            version=version,
            description=description,
            sha256=digest,
            archive_name=archive_name,
        )
        index = self._load_index()
        index.setdefault(pkg_name, {})[version] = asdict(manifest)
        self._save_index(index)
        return manifest

    def search(self, query: str) -> List[PackageManifest]:
        q = query.strip().lower()
        index = self._load_index()
        results: List[PackageManifest] = []
        for pkg_name, versions in sorted(index.items()):
            if not versions:
                continue
            latest_ver = sorted(versions.keys())[-1]
            entry = versions[latest_ver]
            if (
                not q
                or q in pkg_name.lower()
                or q in str(entry.get("description", "")).lower()
            ):
                results.append(PackageManifest(**entry))
        return results

    def install(
        self,
        name: str,
        dest_dir: str | Path,
        version: Optional[str] = None,
    ) -> Path:
        index = self._load_index()
        versions = index.get(name)
        if not versions:
            raise KeyError(f"Package '{name}' not found in registry")
        ver = version or sorted(versions.keys())[-1]
        if ver not in versions:
            raise KeyError(f"Version '{ver}' not found for package '{name}'")

        manifest = PackageManifest(**versions[ver])
        archive_path = self.archives_dir / manifest.archive_name
        if not archive_path.is_file():
            raise FileNotFoundError(f"Archive missing: {archive_path}")

        actual_sha = _sha256_file(archive_path)
        if actual_sha != manifest.sha256:
            raise ValueError(
                f"SHA-256 mismatch for {name}@{ver}: expected {manifest.sha256}, got {actual_sha}"
            )

        target_dir = Path(dest_dir).resolve() / name
        target_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive_path, "r:gz") as tar:
            tar.extractall(target_dir, filter="data")
        return target_dir


class HttpRegistryClient:
    """HTTP client for remote Whisper package registries."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def search(self, query: str, timeout_s: float = 5.0) -> List[PackageManifest]:
        qs = urllib.parse.urlencode({"q": query})
        url = f"{self.base_url}/api/packages/search?{qs}"
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return [PackageManifest(**item) for item in payload.get("packages", [])]


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        pkg_src = root / "my_math"
        (pkg_src / "src").mkdir(parents=True)
        (pkg_src / "src" / "lib.wh").write_text("fn add(a: i64, b: i64) -> i64 { return a + b }\n", encoding="utf-8")

        reg = LocalRegistryClient(root / "registry")
        manifest = reg.publish(pkg_src, name="my_math", version="1.0.0", description="Fast math helpers")
        assert manifest.sha256

        hits = reg.search("math")
        assert len(hits) == 1 and hits[0].name == "my_math"

        installed = reg.install("my_math", root / "project_deps")
        assert (installed / "src" / "lib.wh").is_file()

    print("WHISP-663 REGISTRY CLIENT PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
