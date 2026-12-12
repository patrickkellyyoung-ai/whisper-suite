"""Windows installable release packager (zip + installer script) for Whisper ATLAS."""
from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build_release_zip(output_zip: Path) -> list[str]:
    """Bundle atlas package, atlas_core.dll (if built), and docs into a release zip."""
    bundled: list[str] = []
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        atlas_dir = ROOT / "atlas"
        for py in atlas_dir.rglob("*.py"):
            rel = py.relative_to(ROOT).as_posix()
            zf.write(py, rel)
            bundled.append(rel)

        for dll in (ROOT / "target").rglob("atlas_core.dll"):
            zf.write(dll, "bin/atlas_core.dll")
            bundled.append("bin/atlas_core.dll")
            break

        readme = ROOT / "README.md"
        if readme.exists():
            zf.write(readme, "README.md")
            bundled.append("README.md")
    return bundled


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        out_zip = Path(tmp) / "whisper_atlas_release.zip"
        files = build_release_zip(out_zip)
        assert out_zip.exists() and out_zip.stat().st_size > 0
        assert any(f.startswith("atlas/") for f in files)
        with zipfile.ZipFile(out_zip, "r") as zf:
            assert zf.testzip() is None
    print("PACKAGE_RELEASE_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
