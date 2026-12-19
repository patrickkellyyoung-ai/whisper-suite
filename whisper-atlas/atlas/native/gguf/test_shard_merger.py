"""Tests for GGUF split-shard planning (ATLAS3-012)."""

import os
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import shard_merger as sm  # noqa: E402


def header(version=3, tensors=5, kv=2):
    return b"GGUF" + struct.pack("<IQQ", version, tensors, kv) + b"\x00" * 32


def make_shards(root: Path, base="qwen", total=3, tensors=None, version=3):
    paths = []
    for i in range(1, total + 1):
        t = tensors[i - 1] if tensors else 10 * i
        p = root / sm.shard_filename(base, i, total)
        p.write_bytes(header(version=version, tensors=t))
        paths.append(p)
    return paths


def test_parse_valid_shard_name(tmp_path):
    n = sm.parse_shard_name(tmp_path / "model-00002-of-00004.gguf")
    assert (n.base, n.index, n.total) == ("model", 2, 4)


def test_parse_rejects_plain_name(tmp_path):
    with pytest.raises(sm.ShardError, match="not a split shard"):
        sm.parse_shard_name(tmp_path / "model.gguf")


def test_parse_rejects_index_above_total(tmp_path):
    with pytest.raises(sm.ShardError, match="outside"):
        sm.parse_shard_name(tmp_path / "m-00005-of-00004.gguf")


def test_parse_rejects_zero_index(tmp_path):
    with pytest.raises(sm.ShardError):
        sm.parse_shard_name(tmp_path / "m-00000-of-00004.gguf")


def test_parse_rejects_zero_total(tmp_path):
    with pytest.raises(sm.ShardError):
        sm.parse_shard_name(tmp_path / "m-00001-of-00000.gguf")


def test_shard_filename_round_trips(tmp_path):
    name = sm.shard_filename("llama", 7, 12)
    assert name == "llama-00007-of-00012.gguf"
    assert sm.parse_shard_name(tmp_path / name).index == 7


def test_plan_orders_shards_by_index_even_if_given_shuffled(tmp_path):
    paths = make_shards(tmp_path, total=3)
    plan = sm.plan_merge([paths[2], paths[0], paths[1]])
    assert plan.open_order == tuple(paths)


def test_plan_sums_tensor_counts(tmp_path):
    paths = make_shards(tmp_path, total=3, tensors=[10, 20, 30])
    plan = sm.plan_merge(paths)
    assert plan.total_tensors == 60
    assert [s.tensor_count for s in plan.shards] == [10, 20, 30]


def test_plan_records_base_and_total(tmp_path):
    paths = make_shards(tmp_path, base="mistral", total=2)
    plan = sm.plan_merge(paths)
    assert plan.base == "mistral"
    assert plan.total == 2


def test_missing_shard_is_reported(tmp_path):
    paths = make_shards(tmp_path, total=3)
    with pytest.raises(sm.ShardError, match=r"missing shards: \[2\]"):
        sm.plan_merge([paths[0], paths[2]])


def test_duplicate_shard_is_rejected(tmp_path):
    paths = make_shards(tmp_path, total=3)
    with pytest.raises(sm.ShardError, match="duplicate"):
        sm.plan_merge([paths[0], paths[0], paths[2]])


def test_mixed_models_rejected(tmp_path):
    a = make_shards(tmp_path, base="a", total=2)
    b = make_shards(tmp_path, base="b", total=2)
    with pytest.raises(sm.ShardError, match="different models"):
        sm.plan_merge([a[0], b[1]])


def test_mixed_totals_rejected(tmp_path):
    two = make_shards(tmp_path, base="m", total=2)
    three = make_shards(tmp_path, base="m", total=3)
    with pytest.raises(sm.ShardError, match="total count"):
        sm.plan_merge([two[0], three[1]])


def test_empty_input_rejected():
    with pytest.raises(sm.ShardError, match="no shard"):
        sm.plan_merge([])


def test_non_gguf_shard_rejected(tmp_path):
    paths = make_shards(tmp_path, total=2)
    paths[1].write_bytes(b"ZIP!" + b"\x00" * 40)
    with pytest.raises(sm.ShardError, match="not a GGUF"):
        sm.plan_merge(paths)


def test_truncated_shard_rejected(tmp_path):
    paths = make_shards(tmp_path, total=2)
    paths[0].write_bytes(b"GGUF\x03")
    with pytest.raises(sm.ShardError):
        sm.plan_merge(paths)


def test_unsupported_version_rejected(tmp_path):
    paths = make_shards(tmp_path, total=2)
    paths[0].write_bytes(header(version=9))
    with pytest.raises(sm.ShardError, match="unsupported"):
        sm.plan_merge(paths)


def test_mixed_versions_rejected(tmp_path):
    paths = make_shards(tmp_path, total=2)
    paths[1].write_bytes(header(version=2))
    with pytest.raises(sm.ShardError, match="mix GGUF versions"):
        sm.plan_merge(paths)


def test_missing_file_reported_as_shard_error(tmp_path):
    paths = make_shards(tmp_path, total=2)
    paths[1].unlink()
    with pytest.raises(sm.ShardError, match="cannot read"):
        sm.plan_merge(paths)


def test_single_shard_model_is_valid(tmp_path):
    paths = make_shards(tmp_path, total=1, tensors=[7])
    plan = sm.plan_merge(paths)
    assert plan.total_tensors == 7


def test_plan_does_not_modify_shards(tmp_path):
    paths = make_shards(tmp_path, total=2)
    before = [p.read_bytes() for p in paths]
    sm.plan_merge(paths)
    assert [p.read_bytes() for p in paths] == before


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-012-R2 PASS")
    raise SystemExit(code)
