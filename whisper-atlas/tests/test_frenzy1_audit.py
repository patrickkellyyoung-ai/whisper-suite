"""Frenzy 1 adversarial & authenticity audit for Whisper ATLAS."""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_no_empty_source_files() -> None:
    """Verify no empty Python or Rust source files exist in atlas/ or atlas_core/src/."""
    for folder in (ROOT / "atlas", ROOT / "atlas_core" / "src"):
        if not folder.exists():
            continue
        for p in folder.rglob("*"):
            if p.suffix in (".py", ".rs") and p.name != "__init__.py":
                assert p.stat().st_size > 0, f"Empty source file: {p}"


def test_all_atlas_python_files_parse() -> None:
    """Verify all Python files in atlas/ parse without syntax errors."""
    for p in (ROOT / "atlas").rglob("*.py"):
        src = p.read_text(encoding="utf-8")
        ast.parse(src, filename=str(p))


def test_no_duplicate_weight_files_in_fixtures() -> None:
    """Verify no duplicate model weight files exist in fixtures/."""
    fixtures = ROOT / "fixtures"
    if not fixtures.exists():
        return
    seen: dict[str, Path] = {}
    for p in fixtures.rglob("*"):
        if p.suffix in (".gguf", ".safetensors") and p.is_file():
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            assert digest not in seen, f"Duplicate weight file: {p} == {seen[digest]}"
            seen[digest] = p


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("FRENZY1_AUDIT_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
