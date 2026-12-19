"""WHISP-649: Single-file self-extracting Python+Whisper runner fallback (`--portable-py`)."""

from __future__ import annotations

import base64
import zlib
from pathlib import Path


def build_portable_py_runner(wh_source: str) -> str:
    compressed = zlib.compress(wh_source.encode("utf-8"), level=9)
    b64 = base64.b64encode(compressed).decode("ascii")
    return (
        "#!/usr/bin/env python3\n"
        "import base64, zlib\n"
        f"_PAYLOAD = {b64!r}\n"
        "def extract_wh_source() -> str:\n"
        "    return zlib.decompress(base64.b64decode(_PAYLOAD)).decode('utf-8')\n"
        "if __name__ == '__main__':\n"
        "    print(extract_wh_source())\n"
    )


def write_portable_py_runner(out_path: str | Path, wh_source: str) -> Path:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(build_portable_py_runner(wh_source), encoding="utf-8")
    return dest
