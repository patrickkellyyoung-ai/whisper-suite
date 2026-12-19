from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile
from typing import Dict, List
import zipfile


@dataclass
class ReleaseArtifact:
    name: str
    platform: str
    path: str
    sha256: str
    size_bytes: int


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class GitHubReleaseBundler:
    """Bundles Win/Linux/WASM + .vsix release artifacts with SHA256SUMS.txt."""

    def bundle_release(self, version: str, source_dir: Path, output_dir: Path) -> Dict[str, object]:
        src = Path(source_dir)
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        files = [p for p in src.rglob("*") if p.is_file()]
        if not files:
            raise ValueError(f"No source files found in {src}")

        artifacts: List[ReleaseArtifact] = []

        # 1. Windows ZIP
        win_path = out / f"whisper-lang-{version}-windows-x64.zip"
        with zipfile.ZipFile(win_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                zf.write(f, arcname=f.relative_to(src))
        artifacts.append(self._record(win_path, "windows-x64"))

        # 2. Linux tar.gz
        linux_path = out / f"whisper-lang-{version}-linux-x64.tar.gz"
        with tarfile.open(linux_path, "w:gz") as tf:
            for f in files:
                tf.add(f, arcname=str(f.relative_to(src)))
        artifacts.append(self._record(linux_path, "linux-x64"))

        # 3. WASM bundle
        wasm_path = out / f"whisper-lang-{version}-wasm32.zip"
        with zipfile.ZipFile(wasm_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                zf.write(f, arcname=f.relative_to(src))
        artifacts.append(self._record(wasm_path, "wasm32"))

        # 4. VS Code .vsix
        vsix_path = out / f"whisper-lang-{version}.vsix"
        with zipfile.ZipFile(vsix_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                zf.write(f, arcname=f"extension/{f.relative_to(src)}")
        artifacts.append(self._record(vsix_path, "vscode-vsix"))

        # Write SHA256SUMS.txt
        sums_path = out / "SHA256SUMS.txt"
        sums_lines = [f"{a.sha256}  {a.name}" for a in artifacts]
        sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

        manifest = {
            "version": version,
            "artifacts": [asdict(a) for a in artifacts],
            "sha256sums": str(sums_path),
        }
        manifest_path = out / "release_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    @staticmethod
    def _record(path: Path, platform: str) -> ReleaseArtifact:
        return ReleaseArtifact(
            name=path.name,
            platform=platform,
            path=str(path),
            sha256=sha256_file(path),
            size_bytes=path.stat().st_size,
        )

    @staticmethod
    def verify_checksums(manifest_path: Path) -> bool:
        data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        for item in data["artifacts"]:
            p = Path(item["path"])
            if not p.exists():
                return False
            if sha256_file(p) != item["sha256"]:
                return False
        return True


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        src = tmp_path / "src"
        out = tmp_path / "dist"
        src.mkdir()
        (src / "whisperc.wh").write_text("fn main() { print(\"ok\") }\n", encoding="utf-8")
        (src / "package.json").write_text('{"name": "whisper-lang", "version": "2.0.0"}\n', encoding="utf-8")

        bundler = GitHubReleaseBundler()
        manifest = bundler.bundle_release("2.0.0", src, out)
        assert len(manifest["artifacts"]) == 4
        assert (out / "SHA256SUMS.txt").exists()
        assert bundler.verify_checksums(out / "release_manifest.json") is True
        print(f"WHISP2-147-R2_RELEASE_BUNDLER_PASS artifacts={len(manifest['artifacts'])}")


if __name__ == "__main__":
    main()
