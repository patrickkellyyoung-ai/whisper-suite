"""Golden fixture loader helper (ATLAS-013).

Deterministic paths and SHA-256 verification for fixtures/golden_llama_tiny.

Expected hashes come from reference_outputs.json (written by
scripts/generate_golden_fixtures.py). Only formats with a recorded hash are
hash-verified; formats without one are reported as existence-only, never
given an invented hash.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = ROOT / "fixtures" / "golden_llama_tiny"
REFERENCE_FILE = GOLDEN_DIR / "reference_outputs.json"

# format name -> (relative path, reference_outputs.json key or None)
GOLDEN_FORMATS: dict[str, tuple[str, Optional[str]]] = {
    "gguf_f32": ("model_f32.gguf", "model_f32_gguf_sha256"),
    "gguf_q8_0": ("model_q8_0.gguf", None),
    "safetensors_single": ("single_safetensors/model.safetensors", "single_safetensors_sha256"),
    "safetensors_sharded": ("sharded_safetensors/model.safetensors.index.json", None),
}

CORRUPT_FIXTURES: dict[str, str] = {
    "bad_header": "corrupt/bad_header.safetensors",
    "bad_magic": "corrupt/bad_magic.gguf",
    "truncated": "corrupt/truncated.gguf",
}


def golden_path(relative: str) -> Path:
    return GOLDEN_DIR / relative


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_reference() -> dict:
    return json.loads(REFERENCE_FILE.read_text(encoding="utf-8"))


@dataclass
class FormatCheck:
    name: str
    path: Path
    exists: bool
    expected_sha256: Optional[str]
    actual_sha256: Optional[str]

    @property
    def hash_verified(self) -> bool:
        return self.expected_sha256 is not None and self.actual_sha256 == self.expected_sha256


def verify_golden() -> dict[str, FormatCheck]:
    """Check existence and, where a reference hash exists, the SHA-256 of each golden format."""
    ref = load_reference()
    out: dict[str, FormatCheck] = {}
    for name, (rel, ref_key) in GOLDEN_FORMATS.items():
        path = golden_path(rel)
        exists = path.is_file()
        expected = ref.get(ref_key) if ref_key else None
        actual = sha256_file(path) if exists and expected is not None else None
        out[name] = FormatCheck(name, path, exists, expected, actual)
    return out


def corrupt_fixture_paths() -> dict[str, Path]:
    return {name: golden_path(rel) for name, rel in CORRUPT_FIXTURES.items()}
