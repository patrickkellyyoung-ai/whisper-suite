"""SILICON-144: build, inspect, and reproduce a pure-silicon release archive."""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.package_atlas_v2_silicon import PackageError, build_package, verify_archive  # noqa: E402

PASS_TOKEN = "SILICON_144_PACKAGER_PASS"
WORK = ROOT / "target" / "silicon_144_packaging"


def _project(root: Path) -> Path:
    files = {
        "README.md": "ATLAS release fixture\n",
        "LICENSE": "MIT\n",
        "pyproject.toml": "[project]\nname='fixture'\n",
        "Cargo.toml": "[workspace]\nmembers=['atlas_core']\n",
        "Cargo.lock": "# fixture lock\n",
        "COMPATIBILITY.md": "CPU path verified\n",
        "COMPATIBILITY.json": '{"verified": true}\n',
        "atlas/__init__.py": "PACKAGE_VERSION = 'fixture'\n",
        "atlas/silicon/nvrtc_driver.py": "def get_driver():\n    raise RuntimeError('optional CUDA runtime')\n",
        "atlas/data/dashboard.html": "<main>ATLAS</main>\n",
        "atlas_core/Cargo.toml": "[package]\nname='atlas_core'\nversion='0.1.0'\n",
        "atlas_core/src/lib.rs": "pub fn answer() -> i32 { 42 }\n",
        "dashboard/app.js": "export const backend = 'cpu';\n",
        "examples/hello.wh": "print(42)\n",
        "docs/PURE_SILICON.md": "Pure CPU and GPU routes\n",
        "docs/CROSS_GPU_PURE_SILICON.md": "Adapter matrix\n",
        "docs/CUDA_KERNELS.md": "CUDA kernel notes\n",
        "docs/RELEASE_NOTES_V2.md": "Release notes\n",
        "reports/KNOWN_LIMITATIONS.md": "No bundled weights\n",
        "reports/COMPATIBILITY.md": "Verified matrix\n",
        "scripts/package_atlas_v2_silicon.py": "# source packager\n",
        "scripts/install_atlas_cli.py": "# installer\n",
        "bin/llama-server.exe": "forbidden server payload\n",
        "models/demo.gguf": "not a bundled model\n",
        "target/debug/cache.pyc": "ignored\n",
        "atlas/__pycache__/ignored.pyc": "ignored\n",
    }
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


@pytest.fixture(scope="module")
def release_project() -> Path:
    return _project(WORK / "source")


def test_package_contains_hashed_sources_and_excludes_weights_and_server(release_project: Path) -> None:
    output = WORK / "out" / "atlas-v2.zip"
    result = build_package(release_project, output, version="2.0.0-test")
    manifest = verify_archive(result.archive)
    assert result.file_count == manifest["file_count"] > 0
    assert result.sha256 == hashlib.sha256(result.archive.read_bytes()).hexdigest()
    assert result.sidecar_manifest.is_file()
    with zipfile.ZipFile(result.archive) as archive:
        names = set(archive.namelist())
        assert "atlas/silicon/nvrtc_driver.py" in names
        assert "atlas_core/src/lib.rs" in names
        assert "dashboard/app.js" in names
        assert "release-manifest.json" in names
        assert not any(Path(name).name.casefold() == "llama-server.exe" for name in names)
        assert not any(name.casefold().endswith((".gguf", ".pyc")) for name in names)
    assert manifest["contains_model_weights"] is False
    assert manifest["contains_llama_server"] is False


def test_build_is_reproducible_and_manifest_is_self_consistent(release_project: Path) -> None:
    output = WORK / "out" / "reproducible.zip"
    first = build_package(release_project, output, version="2.0.0-test")
    first_bytes = output.read_bytes()
    second = build_package(release_project, output, version="2.0.0-test")
    assert first.sha256 == second.sha256
    assert first_bytes == output.read_bytes()
    manifest = json.loads(second.sidecar_manifest.read_text(encoding="utf-8"))
    assert manifest == verify_archive(output)
    assert manifest["files"] == sorted(manifest["files"], key=lambda row: row["path"].casefold())


def test_rejects_corrupt_archives_and_prevents_overwriting_source(release_project: Path) -> None:
    output = WORK / "out" / "valid.zip"
    build_package(release_project, output, version="2.0.0-test")
    corrupt = WORK / "out" / "corrupt.zip"
    corrupt.write_bytes(b"not a zip archive")
    with pytest.raises(PackageError, match="cannot verify archive"):
        verify_archive(corrupt)
    readme = release_project / "README.md"
    before = readme.read_bytes()
    with pytest.raises(PackageError, match="cannot replace a release source"):
        build_package(release_project, readme, version="2.0.0-test")
    assert readme.read_bytes() == before


def test_missing_python_or_rust_payload_fails_closed() -> None:
    minimal = WORK / "incomplete"
    (minimal / "atlas").mkdir(parents=True, exist_ok=True)
    (minimal / "atlas" / "__init__.py").write_text("", encoding="utf-8")
    with pytest.raises(PackageError, match="no atlas_core Rust source"):
        build_package(minimal, WORK / "out" / "invalid.zip")


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print(PASS_TOKEN)
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
