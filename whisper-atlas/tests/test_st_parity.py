"""Sharded vs single Safetensors bit-parity test (ATLAS-073).

The golden fixture ships the same tiny Llama as one file
(``single_safetensors/model.safetensors``) and as two shards
(``sharded_safetensors/model-0000N-of-00002.safetensors`` plus
``model.safetensors.index.json``). Sharding is only a storage layout, so every
one of the 21 tensors must come back bit-for-bit identical, with a maximum
absolute difference of exactly 0.0.

Checked two independent ways so one reader's bug cannot hide another's:
  * an independent parser (index.json + shard headers read straight from the
    file format, helpers shared with the ATLAS-053 parity test), and
  * the production ``ShardedSafetensorsSource`` (mmap, NumPy arrays), compared
    against the single file with ``numpy``.

Negative controls on temp copies prove the check can fail: a flipped bit in a
shard, a missing shard, an index that points a tensor at the wrong shard, a
dtype changed in a shard header, and a duplicated tensor.

Run: ``python tests/test_st_parity.py`` (prints the pass token) or
``python -m pytest tests/test_st_parity.py``.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(HERE)):  # explicit, so it also works under `python -I`
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas.sources.sharded_safetensors import (  # noqa: E402
    CorruptShardError,
    MissingShardError,
    ShardedSafetensorsSource,
)
from test_gguf_parity import (  # noqa: E402  (byte-level helpers from ATLAS-053)
    _flip_bit,
    first_diff_index,
    max_abs_diff,
    read_safetensors,
    write_safetensors,
)

GOLDEN = ROOT / "fixtures" / "golden_llama_tiny"
SINGLE = GOLDEN / "single_safetensors" / "model.safetensors"
SHARD_DIR = GOLDEN / "sharded_safetensors"
INDEX = SHARD_DIR / "model.safetensors.index.json"
EXPECTED_TENSORS = 21

Tensors = Dict[str, Tuple[str, Tuple[int, ...], bytes]]


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- independent sharded reader ---------------------------------------------

def load_sharded(directory: Path) -> Tuple[Tensors, Dict[str, str]]:
    """Read ``index.json`` and every shard it names; return (tensors, name->shard).

    Raises if a tensor appears in more than one shard or a shard's header
    disagrees with the index, so a clean return means the layout is sound.
    """
    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = index["weight_map"]
    tensors: Tensors = {}
    placement: Dict[str, str] = {}
    for shard_name in sorted(set(weight_map.values())):
        shard = read_safetensors(directory / shard_name)
        expected = {n for n, s in weight_map.items() if s == shard_name}
        if set(shard) != expected:
            raise ValueError(f"{shard_name}: header {sorted(set(shard) ^ expected)} disagrees with index")
        for name, value in shard.items():
            if name in tensors:
                raise ValueError(f"tensor {name!r} present in two shards")
            tensors[name] = value
            placement[name] = shard_name
    return tensors, placement


def compare_tensors(sharded: Tensors, single: Tensors) -> dict:
    """Byte-level comparison; identical only if dtype, shape and bytes all match."""
    result = {
        "missing_in_sharded": sorted(set(single) - set(sharded)),
        "extra_in_sharded": sorted(set(sharded) - set(single)),
        "different": {},  # name -> (max_abs_diff, first_diff_index)
        "identical": [],
        "max_abs_diff": 0.0,
    }
    for name in sorted(set(single) & set(sharded)):
        s_dtype, s_shape, s_bytes = sharded[name]
        o_dtype, o_shape, o_bytes = single[name]
        if (s_dtype, s_shape) != (o_dtype, o_shape):
            result["different"][name] = (None, None)
        elif s_bytes != o_bytes:
            diff = max_abs_diff(s_dtype, s_bytes, o_bytes)
            result["different"][name] = (diff, first_diff_index(s_dtype, s_bytes, o_bytes))
            result["max_abs_diff"] = max(result["max_abs_diff"], diff if diff is not None else float("inf"))
        else:
            result["identical"].append(name)
    return result


def _is_perfect(r: dict) -> bool:
    return not r["missing_in_sharded"] and not r["extra_in_sharded"] and not r["different"]


def _write_sharded(directory: Path, shards: Dict[str, Tensors], weight_map: Dict[str, str]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for shard_name, tensors in shards.items():
        write_safetensors(directory / shard_name, tensors)
    total = sum(len(b) for t in shards.values() for _, _, b in t.values())
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}), encoding="utf-8")
    return directory


def _real_layout() -> Tuple[Dict[str, Tensors], Dict[str, str]]:
    """The real fixture's shards as {shard: tensors} plus its weight_map."""
    weight_map = json.loads(INDEX.read_text(encoding="utf-8"))["weight_map"]
    shards = {s: read_safetensors(SHARD_DIR / s) for s in sorted(set(weight_map.values()))}
    return shards, dict(weight_map)


# --- the acceptance test: real golden fixtures -------------------------------

def test_all_21_tensors_sharded_equal_single_bit_for_bit_independent_reader():
    single = read_safetensors(SINGLE)
    sharded, _ = load_sharded(SHARD_DIR)
    assert len(single) == len(sharded) == EXPECTED_TENSORS == 21
    result = compare_tensors(sharded, single)
    assert _is_perfect(result), result
    assert len(result["identical"]) == 21
    assert result["max_abs_diff"] == 0.0  # exactly zero


def test_all_21_tensors_via_production_loader_have_exactly_zero_max_difference():
    single = read_safetensors(SINGLE)
    with ShardedSafetensorsSource.from_directory(SHARD_DIR) as src:
        assert len(src) == 21 and sorted(src.tensor_names()) == sorted(single)
        worst = 0.0
        for name, (dtype, shape, raw) in single.items():
            got = src.get_tensor(name)
            ref = np.frombuffer(raw, dtype="<f4").reshape(shape)
            assert got.dtype == np.float32 and got.shape == ref.shape, name
            assert got.tobytes() == raw, f"{name}: bytes differ"  # bit-for-bit
            worst = max(worst, float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64)))))
        assert worst == 0.0
        assert src.validate_total_size() == sum(len(b) for _, _, b in single.values()) == 427264


def test_production_and_independent_readers_agree_with_each_other():
    sharded, _ = load_sharded(SHARD_DIR)
    with ShardedSafetensorsSource.from_directory(SHARD_DIR) as src:
        for name, (dtype, shape, raw) in sharded.items():
            info = src.get_tensor_info(name)
            assert (info.dtype, info.shape, info.nbytes) == (dtype, shape, len(raw)), name
            assert src.get_tensor(name).tobytes() == raw, name


# --- the layout is real sharding, and the totals line up ---------------------

def test_sharding_is_real_two_shards_each_holding_tensors_once():
    sharded, placement = load_sharded(SHARD_DIR)  # raises on duplicate/disagreeing tensors
    shard_names = sorted(set(placement.values()))
    assert len(shard_names) == 2
    counts = {s: sum(1 for v in placement.values() if v == s) for s in shard_names}
    assert all(0 < c < 21 for c in counts.values()) and sum(counts.values()) == 21, counts
    single_bytes = SINGLE.stat().st_size
    shard_bytes = sum((SHARD_DIR / s).stat().st_size for s in shard_names)
    assert _sha(SINGLE) != _sha(SHARD_DIR / shard_names[0])  # different files, same tensors
    assert 0 < (SHARD_DIR / shard_names[0]).stat().st_size < single_bytes
    assert shard_bytes >= 427264  # shards carry all the tensor bytes (+ their own headers)


def test_index_total_size_matches_the_single_files_tensor_bytes():
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    single = read_safetensors(SINGLE)
    assert index["metadata"]["total_size"] == sum(len(b) for _, _, b in single.values()) == 427264
    assert sorted(index["weight_map"]) == sorted(single)


def test_comparison_never_modifies_fixtures_or_writes_files():
    files = [SINGLE, INDEX] + sorted(SHARD_DIR.glob("*.safetensors"))
    before = {p: _sha(p) for p in files}
    listing = sorted(p.name for p in GOLDEN.rglob("*"))
    compare_tensors(load_sharded(SHARD_DIR)[0], read_safetensors(SINGLE))
    with ShardedSafetensorsSource.from_directory(SHARD_DIR) as src:
        for name in src.tensor_names():
            src.get_tensor(name)
    assert {p: _sha(p) for p in files} == before
    assert sorted(p.name for p in GOLDEN.rglob("*")) == listing


# --- negative controls: every kind of sharding fault must be caught ----------

def test_bit_flip_in_a_shard_is_caught_in_both_readers_at_the_exact_tensor():
    shards, weight_map = _real_layout()
    name = "model.layers.1.mlp.down_proj.weight"
    shard_name = weight_map[name]
    dtype, shape, data = shards[shard_name][name]
    elem = 123
    shards[shard_name][name] = (dtype, shape, _flip_bit(data, elem * 4 + 3, bit=5))
    with tempfile.TemporaryDirectory() as tmp:
        bad = _write_sharded(Path(tmp) / "bad", shards, weight_map)
        single = read_safetensors(SINGLE)

        result = compare_tensors(load_sharded(bad)[0], single)
        assert not _is_perfect(result)
        assert list(result["different"]) == [name] and len(result["identical"]) == 20
        diff, where = result["different"][name]
        assert where == elem and diff > 0.0
        assert result["max_abs_diff"] > 0.0

        with ShardedSafetensorsSource.from_directory(bad) as src:
            unequal = [n for n, (_, _, raw) in single.items() if src.get_tensor(n).tobytes() != raw]
            assert unequal == [name]
            got = src.get_tensor(name)
            ref = np.frombuffer(single[name][2], dtype="<f4").reshape(shape)
            assert float(np.max(np.abs(got.astype(np.float64) - ref.astype(np.float64)))) == diff


def test_lowest_mantissa_bit_flip_is_still_caught():
    shards, weight_map = _real_layout()
    name = "model.embed_tokens.weight"
    dtype, shape, data = shards[weight_map[name]][name]
    shards[weight_map[name]][name] = (dtype, shape, _flip_bit(data, 0, bit=0))
    with tempfile.TemporaryDirectory() as tmp:
        bad = _write_sharded(Path(tmp) / "bad", shards, weight_map)
        result = compare_tensors(load_sharded(bad)[0], read_safetensors(SINGLE))
        assert list(result["different"]) == [name] and result["max_abs_diff"] > 0.0


def test_missing_shard_is_reported_by_the_production_loader():
    shards, weight_map = _real_layout()
    victim = sorted(shards)[1]
    lost = sorted(n for n, s in weight_map.items() if s == victim)
    with tempfile.TemporaryDirectory() as tmp:
        keep = {s: t for s, t in shards.items() if s != victim}
        broken = _write_sharded(Path(tmp) / "broken", keep, weight_map)  # index still names the victim
        try:
            load_sharded(broken)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("independent reader must fail on a missing shard")
        with ShardedSafetensorsSource.from_directory(broken) as src:
            problems = src.diagnose_shards()
            assert len(problems) == 1 and isinstance(problems[0], MissingShardError)
            assert problems[0].shard == victim
            try:
                src.get_tensor(lost[0])
            except MissingShardError:
                pass
            else:
                raise AssertionError("reading a tensor on the missing shard must raise")
            healthy = sorted(n for n, s in weight_map.items() if s != victim)[0]
            assert src.get_tensor(healthy).tobytes() == read_safetensors(SINGLE)[healthy][2]


def test_index_pointing_a_tensor_at_the_wrong_shard_is_rejected():
    shards, weight_map = _real_layout()
    name = "model.norm.weight"
    other = [s for s in shards if s != weight_map[name]][0]
    wrong_map = dict(weight_map)
    wrong_map[name] = other  # header still lives in the original shard
    with tempfile.TemporaryDirectory() as tmp:
        bad = _write_sharded(Path(tmp) / "bad", shards, wrong_map)
        try:
            load_sharded(bad)
        except ValueError as exc:
            assert "disagrees with index" in str(exc)
        else:
            raise AssertionError("independent reader must reject index/header disagreement")
        with ShardedSafetensorsSource.from_directory(bad) as src:
            try:
                src.get_tensor(name)
            except CorruptShardError as exc:
                assert "index/header disagree" in str(exc)
            else:
                raise AssertionError("production loader must reject index/header disagreement")


def test_dtype_or_shape_changed_in_a_shard_header_is_caught():
    shards, weight_map = _real_layout()
    name = "model.layers.0.self_attn.k_proj.weight"  # (32, 64): non-square, so a transpose is a real change
    dtype, shape, data = shards[weight_map[name]][name]
    assert shape[0] != shape[1]
    single = read_safetensors(SINGLE)
    with tempfile.TemporaryDirectory() as tmp:
        as_f16 = {s: dict(t) for s, t in shards.items()}
        as_f16[weight_map[name]][name] = ("F16", shape, data)
        r = compare_tensors(load_sharded(_write_sharded(Path(tmp) / "d", as_f16, weight_map))[0], single)
        assert list(r["different"]) == [name] and r["different"][name] == (None, None)

        reshaped = {s: dict(t) for s, t in shards.items()}
        reshaped[weight_map[name]][name] = (dtype, (shape[1], shape[0]), data)
        r = compare_tensors(load_sharded(_write_sharded(Path(tmp) / "s", reshaped, weight_map))[0], single)
        assert list(r["different"]) == [name] and not _is_perfect(r)


def test_tensor_duplicated_across_shards_is_rejected():
    shards, weight_map = _real_layout()
    names = sorted(shards)
    name = sorted(n for n, s in weight_map.items() if s == names[0])[0]
    dup = {s: dict(t) for s, t in shards.items()}
    dup[names[1]][name] = shards[names[0]][name]  # same tensor now in both shards
    dup_map = dict(weight_map)  # index still says shard 0 only
    with tempfile.TemporaryDirectory() as tmp:
        bad = _write_sharded(Path(tmp) / "dup", dup, dup_map)
        try:
            load_sharded(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("a tensor stored twice must be rejected")


def test_missing_and_extra_tensors_are_reported():
    shards, weight_map = _real_layout()
    single = read_safetensors(SINGLE)
    name = "lm_head.weight"
    with tempfile.TemporaryDirectory() as tmp:
        dropped = {s: {n: v for n, v in t.items() if n != name} for s, t in shards.items()}
        dropped_map = {n: s for n, s in weight_map.items() if n != name}
        r = compare_tensors(load_sharded(_write_sharded(Path(tmp) / "m", dropped, dropped_map))[0], single)
        assert r["missing_in_sharded"] == [name] and not _is_perfect(r)

        extra = {s: dict(t) for s, t in shards.items()}
        first = sorted(extra)[0]
        extra[first]["model.extra.weight"] = ("F32", (2,), struct.pack("<2f", 1.0, 2.0))
        extra_map = dict(weight_map)
        extra_map["model.extra.weight"] = first
        r = compare_tensors(load_sharded(_write_sharded(Path(tmp) / "e", extra, extra_map))[0], single)
        assert r["extra_in_sharded"] == ["model.extra.weight"] and not _is_perfect(r)
        assert not r["different"] and len(r["identical"]) == 21  # the 21 real ones are untouched


def test_resharding_the_real_tensors_differently_still_matches_single():
    """Bit-parity is about content, not the split: 3 shards must match single too."""
    single = read_safetensors(SINGLE)
    names = sorted(single)
    thirds = {f"part-{i}.safetensors": {n: single[n] for n in names[i::3]} for i in range(3)}
    weight_map = {n: shard for shard, t in thirds.items() for n in t}
    with tempfile.TemporaryDirectory() as tmp:
        three = _write_sharded(Path(tmp) / "three", thirds, weight_map)
        assert _is_perfect(compare_tensors(load_sharded(three)[0], single))
        with ShardedSafetensorsSource.from_directory(three) as src:
            assert src.validate_total_size() == 427264
            assert all(src.get_tensor(n).tobytes() == single[n][2] for n in names)


# --- runner -----------------------------------------------------------------

def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    failed: List[str] = []
    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS] {name}")
        except Exception as exc:
            failed.append(name)
            print(f"  [FAIL] {name}: {type(exc).__name__}: {exc}")
    result = compare_tensors(load_sharded(SHARD_DIR)[0], read_safetensors(SINGLE))
    print(f"parity: sharded vs single, {len(result['identical'])}/21 tensors identical, "
          f"max_abs_diff={result['max_abs_diff']!r}")
    if failed:
        print(f"ATLAS-073 FAIL {len(failed)}/{len(tests)}: {', '.join(failed)}")
        return 1
    print(f"ATLAS-073 PASS: {len(tests)}/{len(tests)} sharded-vs-single safetensors parity tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
