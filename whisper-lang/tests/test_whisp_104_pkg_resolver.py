"""WHISP-104 acceptance: local/archive resolver installs packages, rejects corruption & ZipSlip."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.pkg.manifest import Manifest, parse_manifest  # noqa: E402
from whisper_lang.pkg.resolver import (  # noqa: E402
    ArchiveSource,
    LocalDirectorySource,
    ResolverError,
    build_registry,
    install_archive,
    install_local,
    resolve_with_sources,
    verify_installed_tree,
)


def _pkg(root: Path, name: str, version: str, deps: dict | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    dep_lines = ""
    if deps:
        dep_lines = "\n[dependencies]\n" + "".join(
            f'{k} = "{v}"\n' for k, v in sorted(deps.items()))
    (root / "whisper.toml").write_text(
        f'[package]\nname = "{name}"\nversion = "{version}"\n'
        f'entry = "src/lib.wh"\nkind = "library"\n{dep_lines}', encoding="utf-8")
    (root / "src").mkdir(exist_ok=True)
    (root / "src" / "lib.wh").write_text(f'print("from {name}")\n', encoding="utf-8")
    return root


def _zip_pkg(path: Path, name: str, version: str, extra_entries: dict | None = None) -> Path:
    pkg_dir = path.parent / f"build-{name}-{version}"
    _pkg(pkg_dir, name, version)
    with zipfile.ZipFile(path, "w") as zf:
        for p in sorted(pkg_dir.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(pkg_dir).as_posix())
        for rel, content in (extra_entries or {}).items():
            zf.writestr(rel, content)
    return path


def test_install_local_directory_package(tmp_path):
    src = _pkg(tmp_path / "srcs" / "mathx", "mathx", "1.2.0")
    dest = tmp_path / "installed"
    resolved = install_local(src, dest, expected_name="mathx")
    assert resolved.name == "mathx" and resolved.version == "1.2.0"
    assert (dest / "mathx" / "src" / "lib.wh").is_file()
    assert verify_installed_tree(dest / "mathx") is True
    # Tampering after install is detected.
    (dest / "mathx" / "src" / "lib.wh").write_text("evil", encoding="utf-8")
    assert verify_installed_tree(dest / "mathx") is False


def test_install_archive_with_checksum(tmp_path):
    archive = _zip_pkg(tmp_path / "mathx-1.2.0.zip", "mathx", "1.2.0")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    resolved = install_archive(archive, tmp_path / "installed", expected_sha256=digest)
    assert resolved.version == "1.2.0" and resolved.archive_sha256 == digest
    assert (resolved.root / "src" / "lib.wh").is_file()
    assert verify_installed_tree(resolved.root) is True


def test_corrupted_archive_rejected_and_cleaned(tmp_path):
    archive = _zip_pkg(tmp_path / "mathx-1.2.0.zip", "mathx", "1.2.0")
    data = bytearray(archive.read_bytes())
    data[-20] ^= 0xFF  # corrupt tail (central directory / CRC region)
    bad = tmp_path / "corrupt.zip"
    bad.write_bytes(bytes(data))
    dest = tmp_path / "installed"
    with pytest.raises(ResolverError):
        install_archive(bad, dest)
    assert not (dest / "mathx").exists()  # no partial install left behind
    # Checksum mismatch with an intact zip is also rejected before extraction.
    with pytest.raises(ResolverError):
        install_archive(archive, tmp_path / "installed2", expected_sha256="0" * 64)


def test_zipslip_entries_rejected(tmp_path):
    evil = _zip_pkg(tmp_path / "evil.zip", "evilpkg", "1.0.0",
                    extra_entries={"../escape.wh": "pwned", "src/../../escape2.wh": "x"})
    dest = tmp_path / "installed"
    with pytest.raises(ResolverError):
        install_archive(evil, dest)
    assert not (tmp_path / "escape.wh").exists()
    assert not (dest / "evilpkg").exists()


def test_resolve_from_local_and_archive_sources(tmp_path):
    _pkg(tmp_path / "locals" / "textlib", "textlib", "0.3.9")
    _pkg(tmp_path / "locals" / "textlib-old", "textlib", "0.3.1")
    archive = _zip_pkg(tmp_path / "mathx-1.9.0.zip", "mathx", "1.9.0",
                       extra_entries={})
    # mathx 1.9.0 depends on textlib ~0.3.0 (rewrite its manifest in the zip src)
    mathx_dir = tmp_path / "mathx-src"
    _pkg(mathx_dir, "mathx", "1.2.0", deps={"textlib": "~0.3.0"})
    with zipfile.ZipFile(archive, "a") as zf:
        zf.writestr("whisper.toml",
                    '[package]\nname = "mathx"\nversion = "1.9.0"\nentry = "src/lib.wh"\n'
                    'kind = "library"\n\n[dependencies]\ntextlib = "~0.3.0"\n')
    manifest = parse_manifest(
        '[package]\nname = "app"\nversion = "0.1.0"\nentry = "main.wh"\n\n'
        '[dependencies]\nmathx = "^1.2.0"\ntextlib = "~0.3.1"\n')
    sources = [LocalDirectorySource(tmp_path / "locals"), ArchiveSource([archive])]
    reg = build_registry(sources)
    assert reg["mathx"]["1.9.0"] == {"textlib": "~0.3.0"}
    locked = resolve_with_sources(manifest, sources)
    by_name = {p.name: p.version for p in locked}
    assert by_name == {"mathx": "1.9.0", "textlib": "0.3.9"}


def test_archive_version_mismatch_rejected(tmp_path):
    archive = _zip_pkg(tmp_path / "mathx-2.0.0.zip", "mathx", "2.0.0")
    manifest = Manifest("app", "0.1.0", "main.wh", dependencies={"mathx": "^1.0.0"})
    with pytest.raises(ResolverError):
        resolve_with_sources(manifest, [ArchiveSource([archive])])


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: local+archive packages resolve, verify SHA-256, and ZipSlip/corruption rejected")
        print("WHISP-104 PASS: local & archive package resolver (whisper pkg)")
    raise SystemExit(rc)
