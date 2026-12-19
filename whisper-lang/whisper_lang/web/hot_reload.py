"""WHISP-479: Live hot-reload on `.wh` save inside `whisper serve --watch`."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List


class HotReloadWatcher:
    """Detects `.wh` file content changes and emits SSE reload events."""

    def __init__(self, watch_dir: str | Path) -> None:
        self.watch_dir = Path(watch_dir)
        self._hashes: Dict[Path, str] = {}
        self.scan()

    def _file_hash(self, path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def scan(self) -> List[Path]:
        changed: List[Path] = []
        if not self.watch_dir.exists():
            return changed
        for path in sorted(self.watch_dir.rglob("*.wh")):
            digest = self._file_hash(path)
            if self._hashes.get(path) != digest:
                if path in self._hashes:
                    changed.append(path)
                self._hashes[path] = digest
        return changed

    def sse_reload_event(self, changed_files: List[Path]) -> str:
        names = [p.name for p in changed_files]
        return f"event: reload\ndata: {','.join(names)}\n\n"
