# ATLAS-065: sharded safetensors loader tests.
#
# Acceptance: reads all 21 tensors seamlessly across 2 shards without merging
# files - against the golden_llama_tiny fixture, cross-checked byte-for-byte
# against the single-file safetensors export of the same model.
#
# Run: python tests/test_sharded_safetensors_atlas065.py
from __future__ import annotations

import hashlib
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.sources.sharded_safetensors import (  # noqa: E402
    ShardedSafetensorsError,
    ShardedSafetensorsSource,
)

FIXTURE = ROOT / "fixtures" / "golden_llama_tiny"
SHARDED = FIXTURE / "sharded_safetensors"
SINGLE = FIXTURE / "single_safetensors" / "model.safetensors"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_single_header(path: Path):
    raw = path.read_bytes()
    (hlen,) = struct.unpack_from("<Q", raw, 0)
    return raw, json.loads(raw[8:8 + hlen]), 8 + hlen


def test_index_resolution_without_opening():
    src = ShardedSafetensorsSource(SHARDED)
    assert src.opened_shards == [], "constructor must not open any shard"
    assert len(src) == 21
    assert src.shards() == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    assert src.tensors_on_shard("model-00001-of-00002.safetensors") == [
        "model.embed_tokens.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
    ]
    assert len(src.tensors_on_shard("model-00002-of-00002.safetensors")) == 11
    assert src.shard_for("lm_head.weight") == "model-00002-of-00002.safetensors"
    assert "model.norm.weight" in src and "nope" not in src
    assert src.opened_shards == [], "index queries opened a shard"
    src.close()


def test_reads_all_21_tensors_matches_single_file():
    raw, header, data_start = read_single_header(SINGLE)
    src = ShardedSafetensorsSource.from_directory(SHARDED)
    before = {p.name: sha256(p) for p in SHARDED.glob("*.safetensors")}

    count = 0
    for name, arr in src.iter_tensors():
        meta = header[name]
        start, end = meta["data_offsets"]
        expected_bytes = raw[data_start + start:data_start + end]
        expected = np.frombuffer(expected_bytes, dtype="<f4").reshape(meta["shape"])
        assert meta["dtype"] == "F32"
        assert arr.dtype == np.dtype("<f4"), (name, arr.dtype)
        assert tuple(arr.shape) == tuple(meta["shape"]), name
        assert arr.tobytes() == expected_bytes, f"{name}: bytes differ from single-file export"
        assert np.array_equal(arr, expected), name
        count += 1
    assert count == 21, count
    assert sorted(src.opened_shards) == sorted(src.shards()), "both shards used, none merged"
    assert src.validate_total_size() == 427264

    # Reading must not have modified (merged/rewritten) any shard file.
    after = {p.name: sha256(p) for p in SHARDED.glob("*.safetensors")}
    assert before == after
    src.close()
    assert src.opened_shards == []


def test_lazy_per_shard_opening():
    src = ShardedSafetensorsSource(SHARDED)
    arr = src.get_tensor("lm_head.weight")          # lives on shard 2 only
    assert arr.shape == (256, 64), arr.shape
    assert src.opened_shards == ["model-00002-of-00002.safetensors"], src.opened_shards

    info = src.get_tensor_info("model.embed_tokens.weight")  # shard 1 on demand
    assert info.shard == "model-00001-of-00002.safetensors"
    assert info.dtype == "F32" and info.shape == (256, 64)
    assert info.nbytes == 256 * 64 * 4 == info.end - info.start
    assert set(src.opened_shards) == set(src.shards())

    # Arrays are copies: closing the source must not invalidate them.
    src.close()
    assert arr.shape == (256, 64) and np.isfinite(arr).all()


def test_errors_are_loud():
    src = ShardedSafetensorsSource(SHARDED)
    for bad_call in (lambda: src.get_tensor("missing.weight"),
                     lambda: src.shard_for("missing.weight"),
                     lambda: src.get_tensor_info("missing.weight")):
        try:
            bad_call()
        except KeyError:
            pass
        else:
            raise AssertionError("missing tensor did not raise KeyError")
    src.close()

    # Corrupt header fixture must be rejected, not silently parsed.
    corrupt = FIXTURE / "corrupt" / "bad_header.safetensors"
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "model-00001-of-00001.safetensors").write_bytes(corrupt.read_bytes())
        index = {"weight_map": {"x.weight": "model-00001-of-00001.safetensors"}}
        (td / "model.safetensors.index.json").write_text(json.dumps(index))
        bad = ShardedSafetensorsSource(td)
        try:
            bad.get_tensor("x.weight")
        except ShardedSafetensorsError:
            pass
        else:
            raise AssertionError("corrupt header was accepted")
        bad.close()

    # Path-traversal shard names in the index are refused at load time.
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"x.weight": "../outside.safetensors"}}))
        try:
            ShardedSafetensorsSource(td)
        except ShardedSafetensorsError:
            pass
        else:
            raise AssertionError("traversal shard name was accepted")

    # A missing shard file surfaces as FileNotFoundError on first use.
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"x.weight": "gone.safetensors"}}))
        missing = ShardedSafetensorsSource(td)
        try:
            missing.get_tensor("x.weight")
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("missing shard did not raise FileNotFoundError")
        missing.close()


def test_context_manager_and_determinism():
    with ShardedSafetensorsSource(SHARDED) as src:
        first = src.get_tensor("model.layers.1.mlp.down_proj.weight")
        second = src.get_tensor("model.layers.1.mlp.down_proj.weight")
    assert np.array_equal(first, second)
    assert first.shape == (64, 128), first.shape
    assert src.opened_shards == [], "context manager closed the shards"


test_index_resolution_without_opening()
test_reads_all_21_tensors_matches_single_file()
test_lazy_per_shard_opening()
test_errors_are_loud()
test_context_manager_and_determinism()

print("ATLAS-065 PASS: 21 tensors read across 2 shards, lazy mmap, byte-identical to single-file export")
print("ATLAS065_SHARDED_SAFETENSORS_OK")
