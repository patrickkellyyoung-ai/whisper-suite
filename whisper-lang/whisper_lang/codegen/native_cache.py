"""WHISP-255: Incremental native build cache (`whisper build --native`)."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Callable


class NativeBuildCache:
    """Content-addressed cache for native `.exe` builds keyed by source graph + compiler flags."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.cache_dir / "index.json"

    @staticmethod
    def compute_key(sources: list[Path], flags: list[str] | None = None) -> str:
        h = hashlib.sha256()
        for f in sorted(flags or []):
            h.update(f.encode("utf-8"))
            h.update(b"\0")
        for src in sorted(sources, key=lambda p: str(p)):
            h.update(str(src).encode("utf-8"))
            h.update(b"\0")
            h.update(Path(src).read_bytes())
            h.update(b"\0")
        return h.hexdigest()

    def build_or_get(
        self,
        sources: list[Path],
        out_exe: Path,
        compile_fn: Callable[[list[Path], Path], Path],
        flags: list[str] | None = None,
    ) -> tuple[Path, bool]:
        """Return `(exe_path, cache_hit)`. Skips `compile_fn` when cached artifact exists."""
        key = self.compute_key(sources, flags)
        cached_exe = self.cache_dir / f"{key}.exe"
        if cached_exe.exists():
            out_exe.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached_exe, out_exe)
            return out_exe, True

        built = compile_fn(sources, out_exe)
        shutil.copy2(built, cached_exe)
        self._record(key, cached_exe)
        return built, False

    def _record(self, key: str, artifact: Path) -> None:
        data: dict[str, str] = {}
        if self.index_path.exists():
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
        data[key] = str(artifact)
        self.index_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
