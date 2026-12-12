"""Lazy shard opening test for the sharded Safetensors loader (ATLAS-076).

Contract under test (``ShardedSafetensorsSource``): constructing the source
reads only the index JSON; a shard is memory-mapped the first time a tensor
stored on it is read, and not before. So requesting only shard-1 tensors must
leave exactly one shard open, and the open count stays 1 until a shard-2
tensor is accessed.

Two kinds of evidence, because the loader's own ``opened_shards`` list is
just its bookkeeping and must not be the only witness:

  * bookkeeping, on the real golden sharded fixture (read-only), and
  * the operating system's view, on a tiny synthetic 2-shard checkpoint: on
    Windows a file that is open or mapped cannot be renamed, so "shard 2 can
    still be renamed while shard 1 is being read" proves shard 2 is not
    mapped, and "shard 2 can no longer be renamed after a shard-2 read" proves
    it now is. (POSIX allows renaming open files, so that part is skipped
    there and the skip is printed.)

The loader has no per-shard eviction call; the only release is ``close()``,
which this test checks returns every shard to the unopened state and lets the
source lazily reopen afterwards.

Run: ``python tests/test_shard_lazy.py`` (prints the pass token) or
``python -m pytest tests/test_shard_lazy.py``.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(HERE)):  # explicit, so it also works under `python -I`
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas.sources.sharded_safetensors import (  # noqa: E402
    MissingShardError,
    ShardedSafetensorsSource,
)
from test_gguf_parity import read_safetensors, write_safetensors  # noqa: E402  (ATLAS-053 helpers)

GOLDEN = ROOT / "fixtures" / "golden_llama_tiny"
SHARD_DIR = GOLDEN / "sharded_safetensors"
SINGLE = GOLDEN / "single_safetensors" / "model.safetensors"
INDEX_NAME = "model.safetensors.index.json"
NOTES: List[str] = []


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _golden_layout() -> Tuple[List[str], Dict[str, str]]:
    """(shard names in first-use index order, weight_map) of the real fixture."""
    weight_map = json.loads((SHARD_DIR / INDEX_NAME).read_text(encoding="utf-8"))["weight_map"]
    shards: List[str] = []
    for shard in weight_map.values():
        if shard not in shards:
            shards.append(shard)
    return shards, weight_map


def _f32(*values: float) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def _synthetic(root: Path) -> Tuple[Path, str, str]:
    """A tiny 2-shard checkpoint (shard A: a,b; shard B: c,d). Returns (dir, A, B)."""
    shard_a, shard_b = "part-A.safetensors", "part-B.safetensors"
    write_safetensors(root / shard_a, {"a": ("F32", (4,), _f32(0, 1, 2, 3)), "b": ("F32", (2,), _f32(9, 8))})
    write_safetensors(root / shard_b, {"c": ("F32", (3,), _f32(5, 6, 7)), "d": ("F32", (1,), _f32(-1))})
    weight_map = {"a": shard_a, "b": shard_a, "c": shard_b, "d": shard_b}
    (root / INDEX_NAME).write_text(json.dumps({"metadata": {"total_size": 40}, "weight_map": weight_map}), encoding="utf-8")
    return root, shard_a, shard_b


def _can_rename(path: Path) -> bool:
    """True if the OS lets us rename the file (and puts it back)."""
    moved = path.with_name(path.name + ".moved")
    try:
        os.rename(path, moved)
    except OSError:  # PermissionError / sharing violation: something holds it open
        return False
    os.rename(moved, path)
    return True


OS_LEVEL = os.name == "nt"


# --- bookkeeping on the real golden fixture (the acceptance test) -------------

def test_constructing_the_source_opens_no_shard():
    with ShardedSafetensorsSource.from_directory(SHARD_DIR) as src:
        assert src.opened_shards == []
        assert len(src) == 21 and len(src.shards()) == 2


def test_only_shard_1_requested_means_exactly_one_shard_open_until_shard_2_is_touched():
    shards, weight_map = _golden_layout()
    shard1, shard2 = shards
    shard1_tensors = [n for n, s in weight_map.items() if s == shard1]
    shard2_tensors = [n for n, s in weight_map.items() if s == shard2]
    assert shard1_tensors and shard2_tensors and len(shard1_tensors) + len(shard2_tensors) == 21

    with ShardedSafetensorsSource.from_directory(SHARD_DIR) as src:
        assert len(src.opened_shards) == 0
        for i, name in enumerate(shard1_tensors, start=1):
            src.get_tensor(name)
            assert src.opened_shards == [shard1], f"after {i} shard-1 reads: {src.opened_shards}"
            assert len(src.opened_shards) == 1
        assert shard2 not in src.opened_shards  # every shard-1 tensor read, shard 2 still untouched

        src.get_tensor(shard2_tensors[0])  # first access to shard 2
        assert src.opened_shards == [shard1, shard2] and len(src.opened_shards) == 2

        for name in shard1_tensors + shard2_tensors:  # reading everything again re-opens nothing
            src.get_tensor(name)
        assert src.opened_shards == [shard1, shard2]


def test_laziness_is_not_just_first_listed_shard_shard_2_alone_opens_only_shard_2():
    shards, weight_map = _golden_layout()
    shard1, shard2 = shards
    with ShardedSafetensorsSource.from_directory(SHARD_DIR) as src:
        name = next(n for n, s in weight_map.items() if s == shard2)
        src.get_tensor(name)
        assert src.opened_shards == [shard2]
        assert shard1 not in src.opened_shards


def test_index_only_queries_never_open_a_shard():
    shards, weight_map = _golden_layout()
    with ShardedSafetensorsSource.from_directory(SHARD_DIR) as src:
        src.tensor_names()
        len(src)
        "model.norm.weight" in src
        src.shards()
        for name in list(weight_map)[:5]:
            assert src.shard_for(name) == weight_map[name]
        for shard in shards:
            src.tensors_on_shard(shard)
        assert src.opened_shards == []


def test_get_tensor_info_opens_only_the_tensors_own_shard():
    shards, weight_map = _golden_layout()
    shard1, shard2 = shards
    with ShardedSafetensorsSource.from_directory(SHARD_DIR) as src:
        name = next(n for n, s in weight_map.items() if s == shard1)
        info = src.get_tensor_info(name)
        assert info.shard == shard1 and info.nbytes > 0
        assert src.opened_shards == [shard1]


def test_iterating_tensors_opens_shards_one_at_a_time_in_index_order():
    shards, weight_map = _golden_layout()
    with ShardedSafetensorsSource.from_directory(SHARD_DIR) as src:
        it = src.iter_tensors()
        first_name, _ = next(it)
        assert src.opened_shards == [weight_map[first_name]]  # one shard after the first yield
        seen = {first_name}
        for name, _ in it:
            seen.add(name)
            assert len(src.opened_shards) <= 2
        assert len(seen) == 21 and src.opened_shards == shards


def test_unknown_tensor_and_missing_shard_do_not_leave_anything_open():
    with tempfile.TemporaryDirectory() as tmp:
        root, shard_a, shard_b = _synthetic(Path(tmp))
        (root / shard_b).unlink()  # shard B is gone; the index still names it
        with ShardedSafetensorsSource.from_directory(root) as src:
            try:
                src.get_tensor("nope")
            except KeyError:
                pass
            else:
                raise AssertionError("unknown tensor must raise KeyError")
            assert src.opened_shards == []
            try:
                src.get_tensor("c")
            except MissingShardError:
                pass
            else:
                raise AssertionError("tensor on a missing shard must raise MissingShardError")
            assert src.opened_shards == []  # the failed open left nothing registered
            assert src.get_tensor("a").tolist() == [0.0, 1.0, 2.0, 3.0]  # healthy shard still lazy-opens
            assert src.opened_shards == [shard_a]


def test_diagnosing_shards_leaves_only_previously_opened_shards_open():
    shards, weight_map = _golden_layout()
    with ShardedSafetensorsSource.from_directory(SHARD_DIR) as src:
        assert src.diagnose_shards() == [] and src.opened_shards == []
        src.get_tensor(next(n for n, s in weight_map.items() if s == shards[0]))
        assert src.diagnose_shards() == []
        assert src.opened_shards == [shards[0]]  # shard 2 was inspected, then closed again


def test_close_releases_every_shard_and_the_source_lazily_reopens():
    shards, weight_map = _golden_layout()
    shard2_tensor = next(n for n, s in weight_map.items() if s == shards[1])
    src = ShardedSafetensorsSource.from_directory(SHARD_DIR)
    src.get_tensor(next(iter(weight_map)))
    src.get_tensor(shard2_tensor)
    assert len(src.opened_shards) == 2
    src.close()
    assert src.opened_shards == []
    src.get_tensor(shard2_tensor)  # lazily reopens, and only that shard
    assert src.opened_shards == [shards[1]]
    src.close()
    assert src.opened_shards == []


def test_lazy_reads_return_the_correct_bytes():
    single = read_safetensors(SINGLE)
    shards, weight_map = _golden_layout()
    with ShardedSafetensorsSource.from_directory(SHARD_DIR) as src:
        for name in [n for n, s in weight_map.items() if s == shards[0]]:
            assert src.get_tensor(name).tobytes() == single[name][2], name
        assert src.opened_shards == [shards[0]]  # correct data AND still only one shard open


def test_fixtures_are_never_modified_and_nothing_is_written():
    files = [SHARD_DIR / INDEX_NAME] + sorted(SHARD_DIR.glob("*.safetensors"))
    before = {p: _sha(p) for p in files}
    listing = sorted(p.name for p in GOLDEN.rglob("*"))
    with ShardedSafetensorsSource.from_directory(SHARD_DIR) as src:
        for name in src.tensor_names():
            src.get_tensor(name)
    assert {p: _sha(p) for p in files} == before
    assert sorted(p.name for p in GOLDEN.rglob("*")) == listing


# --- the operating system's view (Windows: open/mapped files cannot be renamed)

def test_os_level_shard_2_is_not_mapped_until_a_shard_2_tensor_is_read():
    if not OS_LEVEL:
        NOTES.append("OS-level mapping test SKIPPED: this platform allows renaming open files")
        return
    with tempfile.TemporaryDirectory() as tmp:
        root, shard_a, shard_b = _synthetic(Path(tmp))
        path_a, path_b = root / shard_a, root / shard_b
        with ShardedSafetensorsSource.from_directory(root) as src:
            # negative control first: the check can tell "held" from "free"
            assert _can_rename(path_a) and _can_rename(path_b), "nothing should hold either shard yet"

            assert src.get_tensor("a").tolist() == [0.0, 1.0, 2.0, 3.0]  # touch shard A only
            assert not _can_rename(path_a), "shard A must be held open/mapped after a read"
            assert _can_rename(path_b), "shard B must NOT be mapped while only shard A tensors were read"
            assert src.opened_shards == [shard_a]

            assert src.get_tensor("c").tolist() == [5.0, 6.0, 7.0]  # now touch shard B
            assert not _can_rename(path_b), "shard B must be held open/mapped after its first read"
            assert not _can_rename(path_a)
            assert src.opened_shards == [shard_a, shard_b]
        # leaving the context closes the source: both shards are released
        assert _can_rename(path_a) and _can_rename(path_b), "close() must release every shard"
        NOTES.append("OS-level mapping evidence: REAL (Windows rename-while-mapped probe)")


def test_os_level_close_then_reopen_maps_only_what_is_read_again():
    if not OS_LEVEL:
        return
    with tempfile.TemporaryDirectory() as tmp:
        root, shard_a, shard_b = _synthetic(Path(tmp))
        path_a, path_b = root / shard_a, root / shard_b
        src = ShardedSafetensorsSource.from_directory(root)
        src.get_tensor("a")
        src.get_tensor("c")
        assert not _can_rename(path_a) and not _can_rename(path_b)
        src.close()
        assert _can_rename(path_a) and _can_rename(path_b)
        src.get_tensor("d")  # reopen: only shard B
        assert _can_rename(path_a) and not _can_rename(path_b)
        src.close()
        assert _can_rename(path_b)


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
    for note in NOTES:
        print(f"  note: {note}")
    if failed:
        print(f"ATLAS-076 FAIL {len(failed)}/{len(tests)}: {', '.join(failed)}")
        return 1
    print(f"ATLAS-076 PASS: {len(tests)}/{len(tests)} lazy shard opening tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
