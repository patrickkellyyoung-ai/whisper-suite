"""Tests reproducible manifest hashing and truthful release-note rendering."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.generate_v2_release_notes import build_manifest, render_release_notes, sha256_file


def test_manifest_has_stable_relative_hashes_and_excludes_outputs():
    manifest = build_manifest(ROOT)
    assert manifest["algorithm"] == "sha256"
    assert manifest["file_count"] == len(manifest["files"]) > 0
    paths = [row["path"] for row in manifest["files"]]
    assert paths == sorted(paths)
    assert "scripts/generate_v2_release_notes.py" in paths
    assert "reports/SHA256SUMS_V2.json" not in paths
    for row in manifest["files"]:
        assert len(row["sha256"]) == 64 and int(row["sha256"], 16) >= 0
        assert row["bytes"] == (ROOT / Path(row["path"])).stat().st_size


def test_file_hash_matches_standard_library_digest():
    path = ROOT / "pyproject.toml"
    import hashlib
    assert sha256_file(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_release_notes_include_scope_and_integrity_limits():
    note = render_release_notes(version="2.0.0", generated_at="2026-12-14T00:00:00+00:00",
                                manifest={"file_count": 12})
    assert "Whisper ATLAS v2.0.0" in note
    assert "12 files" in note
    assert "not a digital signature" in note
    assert "no unverified speed" in note


def test_missing_render_metadata_is_rejected():
    try:
        render_release_notes(version="", generated_at="now", manifest={"file_count": 0})
    except ValueError:
        pass
    else:
        raise AssertionError("missing release version must fail")


def main():
    test_manifest_has_stable_relative_hashes_and_excludes_outputs()
    test_file_hash_matches_standard_library_digest()
    test_release_notes_include_scope_and_integrity_limits()
    test_missing_render_metadata_is_rejected()
    print("SILICON-149 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
