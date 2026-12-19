"""WHISP-643: Portable zip/installer builder for any user `.wh` app (`whisper ship --zip`)."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Iterable


def package_app_zip(
    out_zip: str | Path,
    files: Iterable[str | Path],
    app_name: str = "whisper_app",
    version: str = "1.0.0",
) -> Path:
    dest = Path(out_zip)
    dest.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"app": app_name, "version": version, "files": []}

    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            p = Path(f)
            if not p.exists():
                raise FileNotFoundError(f"Missing file to package: {p}")
            data = p.read_bytes()
            zf.writestr(p.name, data)
            manifest["files"].append(
                {
                    "name": p.name,
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            )
        zf.writestr("whisper_manifest.json", json.dumps(manifest, indent=2))
    return dest
