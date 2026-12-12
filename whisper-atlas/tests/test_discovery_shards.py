"""ATLAS-032: incomplete shard directory detector tests.

``detect_incomplete_shards`` flags Safetensors directories missing shards
referenced in ``model.safetensors.index.json`` — acceptance: an incomplete
fixture is flagged with the exact missing shard filename. Covered against
the real golden sharded fixture (complete), a tmp copy with one shard
removed (exact missing name), plus invalid-index, empty/invalid weight_map,
and unsafe shard-name (path traversal) hardening.
"""
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.discovery import detect_incomplete_shards  # noqa: E402
from fixture_helpers import golden_path  # noqa: E402

SHARDED = golden_path("sharded_safetensors")
SHARD1 = "model-00001-of-00002.safetensors"
SHARD2 = "model-00002-of-00002.safetensors"


def _write_index(d: Path, weight_map: dict) -> None:
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}),
        encoding="utf-8")


def test_real_golden_sharded_dir_is_complete():
    report = detect_incomplete_shards(SHARDED)
    assert report.complete is True and report.error is None
    assert report.expected_shards == [SHARD1, SHARD2]
    assert report.present_shards == [SHARD1, SHARD2]
    assert report.missing_shards == []


def test_incomplete_fixture_flagged_with_exact_missing_shard(tmp_path):
    inc = tmp_path / "incomplete"
    inc.mkdir()
    shutil.copyfile(SHARDED / "model.safetensors.index.json",
                    inc / "model.safetensors.index.json")
    shutil.copyfile(SHARDED / SHARD1, inc / SHARD1)  # shard 2 deliberately absent
    report = detect_incomplete_shards(inc)
    assert report.complete is False
    assert report.missing_shards == [SHARD2]  # exact filename (acceptance)
    assert report.present_shards == [SHARD1]
    assert report.expected_shards == [SHARD1, SHARD2]


def test_on_disk_incomplete_fixture_flagged():
    """The committed incomplete fixture: index + shard 1 only, shard 2 missing."""
    fixture = ROOT / "fixtures" / "incomplete_sharded_missing_shard2"
    assert (fixture / "model.safetensors.index.json").is_file()
    report = detect_incomplete_shards(fixture)
    assert report.complete is False
    assert report.missing_shards == [SHARD2]
    assert report.present_shards == [SHARD1]


def test_both_shards_missing_and_no_index_cases(tmp_path):
    _write_index(tmp_path, {"a": SHARD1, "b": SHARD2})
    report = detect_incomplete_shards(tmp_path)
    assert report.missing_shards == [SHARD1, SHARD2] and not report.complete

    empty = tmp_path / "noindex"
    empty.mkdir()
    (empty / "model.safetensors").write_bytes(b"x" * 8)
    single = detect_incomplete_shards(empty)
    assert single.complete is True and single.index_path is None
    assert single.expected_shards == [] and single.missing_shards == []


def test_invalid_index_and_weight_map_errors(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text("{not json", encoding="utf-8")
    bad = detect_incomplete_shards(tmp_path)
    assert bad.complete is False and "Invalid index JSON" in bad.error

    _write_index(tmp_path, {})
    empty_wm = detect_incomplete_shards(tmp_path)
    assert empty_wm.complete is False and "Empty weight_map" in empty_wm.error

    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": ["not-a-dict"]}), encoding="utf-8")
    notdict = detect_incomplete_shards(tmp_path)
    assert notdict.complete is False and "weight_map" in notdict.error

    _write_index(tmp_path, {"a": 123})
    nonstr = detect_incomplete_shards(tmp_path)
    assert nonstr.complete is False and "strings" in nonstr.error


def test_unsafe_shard_names_flagged_not_followed(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "evil.safetensors").write_bytes(b"escape-attempt")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _write_index(model_dir, {"a": SHARD1, "b": "../outside/evil.safetensors"})
    (model_dir / SHARD1).write_bytes(b"ok")
    report = detect_incomplete_shards(model_dir)
    assert report.complete is False
    assert "../outside/evil.safetensors" in report.missing_shards
    assert report.present_shards == [SHARD1]
    assert report.error and "Unsafe" in report.error


def test_duplicate_shard_references_deduplicated(tmp_path):
    _write_index(tmp_path, {"a": SHARD1, "b": SHARD1, "c": SHARD2})
    (tmp_path / SHARD1).write_bytes(b"1")
    report = detect_incomplete_shards(tmp_path)
    assert report.expected_shards == [SHARD1, SHARD2]
    assert report.missing_shards == [SHARD2]


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: incomplete shard dirs flagged with exact missing filenames; "
              "invalid/unsafe indexes rejected safely")
        print("ATLAS-032 PASS: incomplete shard directory detector")
    raise SystemExit(rc)
