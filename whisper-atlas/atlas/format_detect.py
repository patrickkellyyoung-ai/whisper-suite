"""Detect model containers from magic bytes, ignoring the filename extension."""

from __future__ import annotations

import json
import struct
import tempfile
from pathlib import Path

GGUF_MAGIC = b"GGUF"
SAFETENSORS = "SAFETENSORS"
UNKNOWN = "UNKNOWN"
# Safetensors headers are a JSON object. Refuse absurd lengths.
_MAX_HEADER = 8 * 1024 * 1024


class FormatDetectError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def detect(path: str | Path) -> str:
    """Return GGUF, SAFETENSORS, or UNKNOWN. Extension is ignored."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FormatDetectError("missing", f"not a file: {file_path}")
    with file_path.open("rb") as handle:
        head = handle.read(8)
        if head.startswith(GGUF_MAGIC):
            return "GGUF"
        if len(head) < 8:
            return UNKNOWN
        (length,) = struct.unpack("<Q", head)
        if length == 0 or length > _MAX_HEADER:
            return UNKNOWN
        header = handle.read(length)
    if len(header) != length:
        return UNKNOWN
    try:
        parsed = json.loads(header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return UNKNOWN
    if not isinstance(parsed, dict):
        return UNKNOWN
    return SAFETENSORS


def _self_test() -> None:
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "golden_llama_tiny" / "model_f32.gguf"
    if not fixture.is_file():
        raise SystemExit(f"missing fixture {fixture}")
    renamed = detect(fixture)
    if renamed != "GGUF":
        raise SystemExit(f"fixture detected {renamed}")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        renamed_path = root / "weights.bin"
        renamed_path.write_bytes(fixture.read_bytes())
        if detect(renamed_path) != "GGUF":
            raise SystemExit("renamed GGUF was not recognized")
        fake = root / "notes.gguf"
        fake.write_text("this is not a model file\n", encoding="utf-8")
        if detect(fake) != UNKNOWN:
            raise SystemExit("fake .gguf was not UNKNOWN")
        header = json.dumps({"__metadata__": {"format": "pt"}, "w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
        blob = struct.pack("<Q", len(header)) + header + b"\x00\x00\x00\x00"
        safe = root / "noext"
        safe.write_bytes(blob)
        if detect(safe) != SAFETENSORS:
            raise SystemExit("safetensors blob was not recognized")
        bad = root / "bad.safetensors"
        bad.write_bytes(struct.pack("<Q", 4) + b"nope")
        if detect(bad) != UNKNOWN:
            raise SystemExit("bad safetensors header was not UNKNOWN")
    print("renamed_gguf=GGUF fake_gguf=UNKNOWN safetensors=SAFETENSORS")
    print("ATLAS-029_OK")
    print("PASS")


def main() -> None:
    _self_test()


if __name__ == "__main__":
    main()
