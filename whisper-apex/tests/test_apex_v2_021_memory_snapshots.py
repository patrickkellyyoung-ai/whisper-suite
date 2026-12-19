"""APEX2-021 acceptance tests: persona memory snapshots with branch/rewind checkpoints."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.personas_v2.memory_snapshots import PersonaMemorySnapshots, SnapshotError  # noqa: E402


def test_checkpoint_captures_state_and_is_immutable():
    s = PersonaMemorySnapshots()
    s.append({"fact": "likes tea"})
    cp = s.checkpoint("first")
    s.append({"fact": "moved to Lisbon"})
    assert s.checkpoint_info(cp)["size"] == 1
    assert s.entries() == [{"fact": "likes tea"}, {"fact": "moved to Lisbon"}]


def test_rewind_restores_entries_and_drops_later_checkpoints():
    s = PersonaMemorySnapshots()
    s.append({"n": 1})
    a = s.checkpoint("a")
    s.append({"n": 2})
    b = s.checkpoint("b")
    s.append({"n": 3})
    s.rewind(a)
    assert s.entries() == [{"n": 1}]
    with pytest.raises(SnapshotError):
        s.rewind(b)  # b was discarded by the rewind


def test_rewind_then_new_edits_do_not_mutate_saved_checkpoint():
    s = PersonaMemorySnapshots()
    s.append({"n": 1})
    a = s.checkpoint()
    s.append({"n": 2})
    s.rewind(a)
    s.append({"n": 99})
    s.rewind(a)
    assert s.entries() == [{"n": 1}]


def test_branch_forks_independently_from_checkpoint():
    s = PersonaMemorySnapshots()
    s.append({"v": "base"})
    cp = s.checkpoint("fork-point")
    s.branch("alt", cp)
    assert s.current_branch == "alt"
    assert s.entries() == [{"v": "base"}]
    s.append({"v": "alt-only"})
    s.switch("main")
    assert s.entries() == [{"v": "base"}]
    s.switch("alt")
    assert s.entries() == [{"v": "base"}, {"v": "alt-only"}]


def test_rewind_on_branch_keeps_other_branches_intact():
    s = PersonaMemorySnapshots()
    s.append({"v": 1})
    cp = s.checkpoint()
    s.branch("alt", cp)
    s.append({"v": "alt-2"})
    s.switch("main")
    s.append({"v": "main-2"})
    m = s.checkpoint()
    s.append({"v": "main-3"})
    s.rewind(m)
    assert s.entries() == [{"v": 1}, {"v": "main-2"}]
    s.switch("alt")
    assert s.entries() == [{"v": 1}, {"v": "alt-2"}]


def test_branch_name_must_be_new_and_nonempty():
    s = PersonaMemorySnapshots()
    cp = s.checkpoint()
    with pytest.raises(SnapshotError):
        s.branch("main", cp)
    with pytest.raises(SnapshotError):
        s.branch("", cp)


def test_unknown_checkpoint_and_branch_raise():
    s = PersonaMemorySnapshots()
    with pytest.raises(SnapshotError):
        s.rewind("cp-9999")
    with pytest.raises(SnapshotError):
        s.switch("ghost")


def test_append_rejects_non_dict_and_non_json():
    s = PersonaMemorySnapshots()
    with pytest.raises(SnapshotError):
        s.append(["not", "a", "dict"])  # type: ignore[arg-type]  # deliberate bad input
    with pytest.raises(SnapshotError):
        s.append({"bad": object()})


def test_entries_returned_are_copies():
    s = PersonaMemorySnapshots()
    s.append({"k": [1]})
    got = s.entries()
    got[0]["k"].append(2)
    assert s.entries() == [{"k": [1]}]


def test_save_and_load_roundtrip(tmp_path):
    s = PersonaMemorySnapshots()
    s.append({"a": 1})
    cp = s.checkpoint("one")
    s.branch("alt", cp)
    s.append({"a": 2})
    path = tmp_path / "snap.json"
    s.save(path)

    loaded = PersonaMemorySnapshots.load(path)
    assert loaded.current_branch == "alt"
    assert loaded.branches() == ["alt", "main"]
    assert loaded.entries() == [{"a": 1}, {"a": 2}]
    loaded.switch("main")
    loaded.rewind(cp)  # checkpoint ids survive the round trip
    assert loaded.entries() == [{"a": 1}]
    # ids issued after load do not collide with existing ones
    new_cp = loaded.checkpoint("after-load")
    assert new_cp != cp


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
