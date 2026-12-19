"""WHISP-589 acceptance: std.rename batch regex/template renamer."""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib import batch_rename as br  # noqa: E402


def _make(d, names):
    for n in names:
        (Path(d) / n).write_text(n, encoding="utf-8")


def test_dry_run_plans_without_touching_disk():
    d = tempfile.mkdtemp()
    _make(d, ["img_01.jpg", "img_02.jpg", "notes.txt"])
    ren = br.plan(d, r"img_(\d+)\.jpg", r"photo-\1.jpg")
    assert [Path(s).name for s, _ in ren] == ["img_01.jpg", "img_02.jpg"]
    assert [Path(t).name for _, t in ren] == ["photo-01.jpg", "photo-02.jpg"]
    assert sorted(p.name for p in Path(d).iterdir()) == ["img_01.jpg", "img_02.jpg", "notes.txt"]


def test_apply_renames_and_journal_then_undo_restores():
    d = tempfile.mkdtemp()
    _make(d, ["a1.txt", "a2.txt"])
    journal = str(Path(d) / "j.json")
    ren = br.plan(d, r"a(\d)\.txt", r"b\1.md")
    assert br.apply(ren, journal) == 2
    assert sorted(p.name for p in Path(d).iterdir() if p.name != "j.json") == ["b1.md", "b2.md"]
    assert br.undo(journal) == 2
    assert sorted(p.name for p in Path(d).iterdir()) == ["a1.txt", "a2.txt"]
    assert (Path(d) / "a1.txt").read_text(encoding="utf-8") == "a1.txt"


def test_named_groups_and_recursive():
    d = tempfile.mkdtemp()
    sub = Path(d) / "sub"
    sub.mkdir()
    _make(d, ["x-2024-report.pdf"])
    _make(str(sub), ["y-2023-memo.pdf"])
    ren = br.plan(d, r"(?P<w>\w)-(?P<yr>\d{4})-(?P<n>\w+)\.pdf", r"\g<yr>_\g<n>_\g<w>.pdf", recursive=True)
    names = sorted(Path(t).name for _, t in ren)
    assert names == ["2023_memo_y.pdf", "2024_report_x.pdf"]


def test_collision_is_rejected_without_renaming():
    d = tempfile.mkdtemp()
    _make(d, ["a1.txt", "a2.txt"])
    try:
        br.plan(d, r"a\d\.txt", "same.txt")
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate destination must raise ValueError")
    assert sorted(p.name for p in Path(d).iterdir()) == ["a1.txt", "a2.txt"]


def test_existing_destination_is_rejected():
    d = tempfile.mkdtemp()
    _make(d, ["old.txt", "new.txt"])
    try:
        br.plan(d, r"old\.txt", "new.txt")
    except FileExistsError:
        return
    raise AssertionError("existing destination must raise FileExistsError")


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
    print(f"WHISP-589 batch_rename: PASS {len(tests)}/{len(tests)} tests")
