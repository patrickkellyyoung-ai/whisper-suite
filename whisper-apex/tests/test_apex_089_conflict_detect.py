"""APEX-089 acceptance tests: file ownership & output conflict detector.

Acceptance: "surfaces overlapping file locks prior to merge."
"""

import pytest

from apex.planning.conflict_detect import (
    ACCESS_READ,
    ACCESS_WRITE,
    ConflictDetector,
)


def make_detector(tmp_path, clock=None):
    if clock is None:
        return ConflictDetector(tmp_path)
    return ConflictDetector(tmp_path, now_fn=lambda: clock[0])


def test_first_write_claim_registers(tmp_path):
    detector = make_detector(tmp_path)
    result = detector.claim("alice", ["src/app.py"])
    assert result.ok
    assert result.claimed == ["src/app.py"]
    assert detector.holders("src/app.py")[0].worker == "alice"


def test_overlapping_write_conflicts_and_registers_nothing(tmp_path):
    detector = make_detector(tmp_path)
    detector.claim("alice", ["src/app.py", "src/util.py"])
    result = detector.claim("bob", ["src/new.py", "src/app.py"])
    assert not result.ok
    assert [c.holder for c in result.conflicts] == ["alice"]
    # All-or-nothing: the innocent path in the same claim was not registered.
    assert detector.release("bob", "src/new.py") == 0
    assert detector.holders("src/new.py") == []


def test_read_semantics(tmp_path):
    detector = make_detector(tmp_path)
    detector.claim("alice", ["a.py"])  # write
    assert not detector.claim("bob", ["a.py"], access=ACCESS_READ).ok
    detector.release("alice")
    assert detector.claim("bob", ["a.py"], access=ACCESS_READ).ok
    assert detector.claim("carol", ["a.py"], access=ACCESS_READ).ok, "read/read shares"
    assert not detector.claim("dave", ["a.py"], access=ACCESS_WRITE).ok, "write vs held read"


def test_directory_claim_covers_nested_paths(tmp_path):
    detector = make_detector(tmp_path)
    assert detector.claim("alice", ["src"]).ok
    assert not detector.claim("bob", ["src/deep/app.py"]).ok
    assert not detector.claim("bob", ["src"]).ok
    assert detector.claim("bob", ["other/app.py"]).ok


def test_same_worker_reclaim_renews_not_conflicts(tmp_path):
    detector = make_detector(tmp_path)
    assert detector.claim("alice", ["a.py"]).ok
    again = detector.claim("alice", ["a.py"])
    assert again.ok
    assert len(detector.active_claims()) == 1


def test_expired_claims_prune(tmp_path):
    clock = [1000.0]
    detector = make_detector(tmp_path, clock=clock)
    detector.claim("alice", ["a.py"], ttl=10)
    clock[0] += 11
    result = detector.claim("bob", ["a.py"])
    assert result.ok, "expired alice claim must not block bob"


def test_detect_surfaces_intra_batch_conflicts_without_mutating(tmp_path):
    detector = make_detector(tmp_path)
    detector.claim("alice", ["held.py"])
    conflicts = detector.detect([
        ("bob", "new.py", ACCESS_WRITE),
        ("carol", "new.py", ACCESS_WRITE),
        ("dave", "held.py", ACCESS_WRITE),
        ("erin", "new.py", ACCESS_READ),
    ])
    held = [c for c in conflicts if c.path == "held.py"]
    same_file = [c for c in conflicts if c.path == "new.py"]
    assert len(held) == 1 and held[0].holder == "alice"
    assert len(same_file) >= 1, "bob vs carol intra-batch conflict must surface"
    # Dry run mutated nothing: only alice's original claim exists.
    assert [c.worker for c in detector.active_claims()] == ["alice"]


def test_release_counts_and_all(tmp_path):
    detector = make_detector(tmp_path)
    detector.claim("alice", ["a.py", "b.py"])
    detector.claim("bob", ["c.py"])
    assert detector.release("alice", "a.py") == 1
    assert detector.release("alice") == 1
    assert detector.release("nobody") == 0
    assert [c.path for c in detector.active_claims()] == ["c.py"]


def test_contradictory_outputs(tmp_path):
    detector = make_detector(tmp_path)
    report = detector.contradictory_outputs({
        "alice": {"src/app.py": "h1", "src/util.py": "h9"},
        "bob": {"src/app.py": "h2"},
        "carol": {"src/util.py": "h9"},
    })
    assert [c["path"] for c in report["contradictions"]] == ["src/app.py"]
    assert report["contradictions"][0]["workers"] == {"alice": "h1", "bob": "h2"}
    assert [d["path"] for d in report["duplicates"]] == ["src/util.py"]


def test_escaping_paths_and_bad_inputs_rejected(tmp_path):
    detector = make_detector(tmp_path)
    with pytest.raises(ValueError):
        detector.claim("alice", ["../outside.py"])
    with pytest.raises(ValueError):
        detector.claim("", ["a.py"])
    with pytest.raises(ValueError):
        detector.claim("alice", ["a.py"], access="execute")
    with pytest.raises(ValueError):
        detector.claim("alice", [])


def test_absolute_paths_inside_root_canonicalize(tmp_path):
    detector = make_detector(tmp_path)
    result = detector.claim("alice", [str(tmp_path / "a.py")])
    assert result.ok and result.claimed == ["a.py"]
    conflict = detector.claim("bob", ["./a.py"])
    assert not conflict.ok
