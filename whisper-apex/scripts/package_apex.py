"""Portable APEX release packager creating a checksummed zip bundle."""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from typing import Any, Dict, Sequence


def package_release(
    source_dir: str,
    out_zip: str,
    include_dirs: Sequence[str] = ("apex", "ui", "scripts"),
) -> Dict[str, Any]:
    """Package `include_dirs` from `source_dir` into a portable zip with `manifest.json`."""
    os.makedirs(os.path.dirname(os.path.abspath(out_zip)), exist_ok=True)
    files_manifest: list[Dict[str, Any]] = []

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for sub in include_dirs:
            root = os.path.join(source_dir, sub)
            if not os.path.isdir(root):
                continue
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", ".git", ".pytest_cache"))
                for fname in sorted(filenames):
                    if fname.endswith((".pyc", ".pyo")):
                        continue
                    full_path = os.path.join(dirpath, fname)
                    rel_path = os.path.relpath(full_path, source_dir).replace("\\", "/")
                    with open(full_path, "rb") as f:
                        data = f.read()
                    sha = hashlib.sha256(data).hexdigest()
                    zf.writestr(rel_path, data)
                    files_manifest.append({"path": rel_path, "bytes": len(data), "sha256": sha})

        manifest = {
            "package": "whisper_apex",
            "file_count": len(files_manifest),
            "total_bytes": sum(f["bytes"] for f in files_manifest),
            "files": files_manifest,
        }
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))
    return manifest
