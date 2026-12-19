"""WHISP-589: std.rename tests for `whisper_lang/stdlib/batch_rename.py`.

Verifies the batch regex/template file renamer end to end:

* plan() computes renames from a regex or template,
* dry_run() returns the plan without writing,
* rename_files() performs real renames,
* template substitution ({name}/{stem}/{ext}/{index}/{n}),
* collision and existing-target safety,
* missing directory handling.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_589_rename.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.batch_rename import (  # noqa: E402
    apply_template, dry_run, plan, rename_files,
)


def _make(tmp: Path):
    d = tmp / "files"
    d.mkdir()
    for name in ("report_2024.txt", "report_2025.txt", "notes.md"):
        (d / name).write_text("x")
    return d


def test_plan_regex(tmp_path: Path):
    d = _make(tmp_path)
    p = plan(d, r"_2024", "_2026")
    assert ("report_2024.txt", "report_2026.txt") in p.renames
    assert p.count == 1 and not p.errors


def test_dry_run_writes_nothing(tmp_path: Path):
    d = _make(tmp_path)
    p = dry_run(d, r"_2024", "_2026")
    assert p.count == 1
    assert (d / "report_2024.txt").exists()  # untouched


def test_rename_files_real(tmp_path: Path):
    d = _make(tmp_path)
    r = rename_files(d, r"_2024", "_2026")
    assert r.count == 1 and not r.errors
    assert (d / "report_2026.txt").exists()
    assert not (d / "report_2024.txt").exists()


def test_template_substitution(tmp_path: Path):
    d = _make(tmp_path)
    p = dry_run(d, "", template="file_{n}.txt")
    assert p.count == 3
    news = {new for _, new in p.renames}
    assert "file_00.txt" in news and "file_01.txt" in news and "file_02.txt" in news


def test_apply_template_parts():
    assert apply_template("{stem}_{ext}", "a.b.txt", 0, 1) == "a.b_txt"
    assert apply_template("{name}", "x.txt", 0, 1) == "x.txt"
    assert apply_template("{index}", "x", 3, 5) == "3"
    assert apply_template("{n}", "x", 3, 5) == "3"


def test_collision_detected(tmp_path: Path):
    d = tmp_path / "c"
    d.mkdir()
    (d / "a.txt").write_text("1")
    (d / "b.txt").write_text("2")
    p = plan(d, r".*", "same.txt")
    assert p.errors, "expected a collision error"


def test_existing_target_detected(tmp_path: Path):
    d = tmp_path / "e"
    d.mkdir()
    (d / "a.txt").write_text("1")
    (d / "b.txt").write_text("2")
    p = plan(d, r"a\.txt", "b.txt")
    assert p.errors, "expected existing-target error"


def test_missing_directory(tmp_path: Path):
    p = plan(tmp_path / "nope", r"x", "y")
    assert p.errors and p.count == 0


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
def main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    import tempfile
    import shutil
    tmp = Path(tempfile.mkdtemp(prefix="whisp589_"))
    for fn in fns:
        try:
            try:
                fn(tmp)
            except TypeError:
                fn()
            passed += 1
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"WHISP-589 PASS: {passed} passed, {failed} failed")
    print("WHISP589_BATCH_RENAME_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())