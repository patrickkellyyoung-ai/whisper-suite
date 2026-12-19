"""Build clean, checksummed Whisper Lang v1.0.0 release zips (compiler-only, optional IDE, and full)."""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

REPO = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_lang")
DIST = Path(r"C:\Users\Kelly\Desktop\Projects\release_dist")
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "target", "build", "dist", ".whisper_cache", "Fred_load"}


def _should_skip(rel: Path) -> bool:
    for part in rel.parts:
        if part in SKIP_DIRS:
            return True
    if rel.suffix in (".pyc", ".exe", ".pdb"):
        return True
    return False


def _make_zip(name: str, filter_fn) -> tuple[Path, str]:
    DIST.mkdir(parents=True, exist_ok=True)
    zpath = DIST / name
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(REPO.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(REPO)
            if _should_skip(rel) or not filter_fn(rel):
                continue
            zf.write(p, arcname=str(Path("whisper-lang") / rel))
    h = hashlib.sha256(zpath.read_bytes()).hexdigest()
    (DIST / f"{name}.sha256.txt").write_text(f"{h}  {name}\n", encoding="utf-8")
    return zpath, h


def main() -> None:
    z1, h1 = _make_zip("whisper-lang-compiler-v1.0.0.zip", lambda r: r.parts[0] != "ide")
    z2, h2 = _make_zip("whisper-lang-ide-v1.0.0.zip", lambda r: r.parts[0] == "ide" or r.name in ("README.md", "LICENSE", "THIRD_PARTY_NOTICES.md"))
    z3, h3 = _make_zip("whisper-lang-full-v1.0.0.zip", lambda r: True)
    for z, h in ((z1, h1), (z2, h2), (z3, h3)):
        print(f"{z.name:36s} {z.stat().st_size/1e6:5.2f} MB  sha256={h[:16]}...")


if __name__ == "__main__":
    main()
