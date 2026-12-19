"""WHISP-573: Built-in `std.download` resumable streaming downloader with progress & SHA-256."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path
from typing import Callable, Optional


def download_stream(
    url: str,
    dest_path: str | Path,
    expected_sha256: Optional[str] = None,
    chunk_size: int = 8192,
    on_progress: Optional[Callable[[int], None]] = None,
) -> str:
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.exists() else 0

    req = urllib.request.Request(url)
    if existing > 0:
        req.add_header("Range", f"bytes={existing}-")

    mode = "ab" if existing > 0 else "wb"
    total_bytes = existing
    with urllib.request.urlopen(req, timeout=15) as resp, dest.open(mode) as fh:
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            fh.write(chunk)
            total_bytes += len(chunk)
            if on_progress:
                on_progress(total_bytes)

    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    if expected_sha256 and digest != expected_sha256:
        raise ValueError(f"SHA-256 mismatch: expected {expected_sha256}, got {digest}")
    return digest
