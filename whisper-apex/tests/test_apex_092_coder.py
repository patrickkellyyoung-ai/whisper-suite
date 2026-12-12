"""APEX-092: the coding specialist fixes a real bug in a real repo and proves it."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.planning.specialist_coder import (  # noqa: E402
    CodingRefused,
    CodingSpecialist,
    Edit,
    bug_fix_strategy,
)


def _make_repo(tmp_path: Path) -> Path:
    (tmp_path / "calc.py").write_text(
        "def add(a, b):\n    return a - b\n\n\n"
        "def mul(a, b):\n    return a * b\n\n\n"
        "def is_even(n):\n    return n % 2 == 1\n",
        encoding="utf-8",
    )
    (tmp_path / "test_calc.py").write_text(
        "import calc\n\n\n"
        "def test_add():\n    assert calc.add(2, 3) == 5\n\n\n"
        "def test_mul():\n    assert calc.mul(2, 3) == 6\n\n\n"
        "def test_is_even():\n    assert calc.is_even(4) is True\n    assert calc.is_even(3) is False\n",
        encoding="utf-8",
    )
    return tmp_path


def _pytest_and_count(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", *args],
        cwd=repo,
        capture_output=True,
        text=True,
    )


def test_repo_starts_red_then_specialist_makes_it_green(tmp_path):
    repo = _make_repo(tmp_path)
    red = _pytest_and_count(repo)
    assert red.returncode != 0, "the fixture repo must genuinely fail before the fix"
    assert "2 failed" in red.stdout

    specialist = CodingSpecialist(repo, test_targets=["test_calc.py"], max_attempts=3)
    before = specialist.run_tests()
    assert before.ok is False
    assert before.counts["failed"] == 2

    outcome = specialist.fix([
        bug_fix_strategy("return a - b", "return a + b", needle="return a - b"),
        bug_fix_strategy("return n % 2 == 1", "return n % 2 == 0", needle="return n % 2 == 1"),
    ])
    assert outcome.ok is True, outcome.notes
    assert outcome.final_report is not None and outcome.final_report.ok is True
    assert outcome.final_report.counts["failed"] == 0
    assert outcome.files_changed == ["calc.py"]
    assert "--- a/calc.py" in outcome.patch and "+++ b/calc.py" in outcome.patch
    assert "+    return a + b" in outcome.patch
    assert "+    return n % 2 == 0" in outcome.patch
    assert len(outcome.attempts) == 2 and outcome.attempts[0].passed is False

    green = _pytest_and_count(repo)
    assert green.returncode == 0, green.stdout + green.stderr
    assert "3 passed" in green.stdout

    import_line = "import calc\nassert calc.add(2, 3) == 5 and calc.is_even(4) is True\n"
    (repo / "check_import.py").write_text(import_line, encoding="utf-8")
    done = subprocess.run([sys.executable, "check_import.py"], cwd=repo)
    assert done.returncode == 0


def test_failed_attempt_is_reverted_byte_for_byte(tmp_path):
    repo = _make_repo(tmp_path)
    original = (repo / "calc.py").read_bytes()
    specialist = CodingSpecialist(repo, test_targets=["test_calc.py"], max_attempts=2)

    outcome = specialist.fix([
        # Fixes add() but breaks mul(): must not be kept.
        bug_fix_strategy("return a - b", "return a + b", needle="return a - b"),
        bug_fix_strategy("return a * b", "return a + b", needle="return a * b"),
    ])
    assert outcome.ok is False
    assert outcome.accepted == []
    assert (repo / "calc.py").read_bytes() == original
    assert all(attempt.reverted for attempt in outcome.attempts)
    assert outcome.final_report is not None and outcome.final_report.ok is False


def test_attempt_and_file_bounds_are_hard(tmp_path):
    repo = _make_repo(tmp_path)
    specialist = CodingSpecialist(repo, test_targets=["test_calc.py"], max_attempts=1)
    outcome = specialist.fix([
        bug_fix_strategy("return a - b", "return a + b", needle="return a - b"),
        bug_fix_strategy("return n % 2 == 1", "return n % 2 == 0", needle="return n % 2 == 1"),
    ])
    assert len(outcome.attempts) == 1, "max_attempts=1 must cap the loop"
    assert outcome.ok is False  # add() alone is not enough, and no second attempt ran
    assert (repo / "calc.py").read_text(encoding="utf-8").count("return a - b") == 1

    capped = CodingSpecialist(repo, test_targets=["test_calc.py"], max_file_edits=1)
    with pytest.raises(CodingRefused) as info:
        capped.apply_edits([
            Edit(path="calc.py", old="def add(a, b):", new="def add(a, b):  # touch"),
            Edit(path="test_calc.py", old="def test_add():", new="def test_add():  # touch"),
        ])
    assert "more than 1 files" in str(info.value)

    with pytest.raises(CodingRefused):
        CodingSpecialist(repo, max_attempts=0)
    with pytest.raises(CodingRefused):
        CodingSpecialist(repo / "missing", max_attempts=1)


def test_edits_outside_repo_and_foreign_suffixes_are_refused(tmp_path):
    repo = _make_repo(tmp_path)
    outside = tmp_path.parent / "outside_target.py"
    outside.write_text("SECRET = 1\n", encoding="utf-8")
    specialist = CodingSpecialist(repo, max_attempts=1)

    with pytest.raises(CodingRefused):
        specialist.apply_edits([Edit(path=str(outside), old="SECRET = 1", new="SECRET = 2")])
    with pytest.raises(CodingRefused):
        specialist.apply_edits([Edit(path="../outside_target.py", old="SECRET = 1", new="SECRET = 2")])
    with pytest.raises(CodingRefused):
        specialist.apply_edits([Edit(path="notes.txt", old="a", new="b")])
    assert outside.read_text(encoding="utf-8") == "SECRET = 1\n"

    (repo / "notes.txt").write_text("hello\n", encoding="utf-8")
    with pytest.raises(CodingRefused):
        specialist.apply_edits([Edit(path="notes.txt", old="hello", new="bye")])

    with pytest.raises(CodingRefused):
        CodingSpecialist(repo / "calc.py", max_attempts=1)


def test_ambiguous_anchor_is_refused_not_guessed(tmp_path):
    repo = _make_repo(tmp_path)
    (repo / "twin.py").write_text("VALUE = 'return a - b'\n", encoding="utf-8")
    specialist = CodingSpecialist(repo, test_targets=["test_calc.py"], max_attempts=1)

    strategy = bug_fix_strategy("return a - b", "return a + b", needle="return a - b")
    outcome = specialist.fix([strategy])
    assert outcome.ok is False
    assert outcome.attempts[0].refusal is not None
    assert "refusing to guess" in outcome.attempts[0].refusal
    assert (repo / "calc.py").read_text(encoding="utf-8").count("return a - b") == 1

    dup = repo / "dup.py"
    dup.write_text("x = 'return a + b'\ny = 'return a + b'\n", encoding="utf-8")
    with pytest.raises(CodingRefused) as info:
        specialist.apply_edits([Edit(path="dup.py", old="return a + b", new="return a - b")])
    assert "exactly once" in str(info.value)
    assert dup.read_text(encoding="utf-8").count("return a + b") == 2

    # A single unique anchor in the same file still applies cleanly.
    applied = specialist.apply_edits([
        Edit(path="calc.py", old="def add(a, b):", new="def add(a, b):  # fixed"),
    ])
    assert applied[0].diff.startswith("--- a/calc.py")


def test_search_and_scan_cover_repo_sources(tmp_path):
    repo = _make_repo(tmp_path)
    (repo / "__pycache__").mkdir()
    (repo / "__pycache__" / "junk.py").write_text("BUG = 1\n", encoding="utf-8")
    specialist = CodingSpecialist(repo, max_attempts=1)

    files = specialist.scan()
    assert "calc.py" in files and "test_calc.py" in files
    assert not any("__pycache__" in name for name in files)
    hits = specialist.search("return a - b")
    assert hits == [("calc.py", 2)]
    assert specialist.relative(str(repo / "calc.py")) == "calc.py"

    payload = specialist.fix([]).to_dict()
    assert payload["ok"] is False and payload["notes"]


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-s"])
    if rc == 0:
        print("APEX_092 PASS: coding specialist scans a real repo, applies bounded exact edits, "
              "runs the real pytest suite, keeps only verified patches and reverts everything else")
        print("APEX_092_OK")
    raise SystemExit(rc)
