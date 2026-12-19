"""Tests for the auto-fix verification sandbox (WHISP-383)."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.fix_verifier import (  # noqa: E402
    PASS_TOKEN,
    FileChange,
    FixVerificationError,
    FixVerifier,
    PatchError,
    apply_unified_diff,
    guarded_apply,
)

ORIGINAL = "def add(a, b):\n    return a * b\n"
FIXED = "def add(a, b):\n    return a + b\n"


@pytest.fixture()
def project(tmp_path):
    (tmp_path / "calculator.py").write_text(ORIGINAL, encoding="utf-8")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    return tmp_path


def _verifier(project, runner=None, command=None):
    return FixVerifier(project, command or [sys.executable, "-c", "pass"], runner=runner)


def _ok_runner(argv, cwd, timeout):
    return 0, "all good\n"


def _fail_runner(argv, cwd, timeout):
    return 1, "1 failed\n"


# ------------------------------------------------------------------ diffs
def test_apply_single_hunk():
    diff = ("@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a * b\n+    return a + b\n")
    assert apply_unified_diff(ORIGINAL, diff) == FIXED


def test_apply_multiple_hunks():
    source = "".join(f"line{i}\n" for i in range(1, 11))
    diff = (
        "@@ -2,1 +2,1 @@\n-line2\n+LINE2\n"
        "@@ -8,1 +8,1 @@\n-line8\n+LINE8\n"
    )
    patched = apply_unified_diff(source, diff)
    assert "LINE2" in patched and "LINE8" in patched
    assert "line3\n" in patched


def test_apply_pure_insertion():
    source = "a\nc\n"
    diff = "@@ -1,0 +2,1 @@\n+b\n"
    assert apply_unified_diff(source, diff) == "a\nb\nc\n"


def test_apply_pure_deletion():
    source = "a\nb\nc\n"
    diff = "@@ -2,1 +2,0 @@\n-b\n"
    assert apply_unified_diff(source, diff) == "a\nc\n"


def test_context_mismatch_raises():
    diff = "@@ -1,2 +1,2 @@\n def missing(a):\n-    return 1\n+    return 2\n"
    with pytest.raises(PatchError):
        apply_unified_diff(ORIGINAL, diff)


def test_diff_without_hunks_rejected():
    with pytest.raises(PatchError):
        apply_unified_diff(ORIGINAL, "--- a\n+++ b\n")


def test_malformed_hunk_header_rejected():
    with pytest.raises(PatchError):
        apply_unified_diff(ORIGINAL, "@@ nonsense @@\n-x\n+y\n")


def test_hunk_beyond_end_of_file_rejected():
    with pytest.raises(PatchError):
        apply_unified_diff("only one line\n", "@@ -50,1 +50,1 @@\n-x\n+y\n")


def test_no_newline_marker_is_tolerated():
    source = "value = 1"
    diff = "@@ -1,1 +1,1 @@\n-value = 1\n+value = 2\n\\ No newline at end of file\n"
    assert apply_unified_diff(source, diff) == "value = 2\n"


# ------------------------------------------------------------------ prepare
def test_prepare_marks_new_files(project):
    verifier = _verifier(project)
    changes = verifier.prepare({"pkg/extra.py": "x = 1\n"}, allow_new_files=True)
    assert changes[0].is_new is True
    assert changes[0].relative_path == "pkg/extra.py"


def test_prepare_rejects_missing_file(project):
    with pytest.raises(PatchError):
        _verifier(project).prepare({"nope.py": "x\n"})


def test_prepare_rejects_path_traversal(project):
    with pytest.raises(PatchError):
        _verifier(project).prepare({"../escape.py": "x\n"}, allow_new_files=True)


def test_prepare_rejects_absolute_path_outside_root(project, tmp_path):
    outside = tmp_path.parent / "outside.py"
    with pytest.raises(PatchError):
        _verifier(project).prepare({str(outside): "x\n"}, allow_new_files=True)


def test_prepare_rejects_ignored_directory(project):
    (project / ".git").mkdir()
    (project / ".git" / "config").write_text("x\n", encoding="utf-8")
    with pytest.raises(PatchError):
        _verifier(project).prepare({".git/config": "y\n"})


def test_prepare_rejects_duplicate_paths(project):
    with pytest.raises(PatchError):
        _verifier(project).prepare({"calculator.py": "a\n", "./calculator.py": "b\n"})


def test_prepare_rejects_directory_target(project):
    with pytest.raises(PatchError):
        _verifier(project).prepare({"pkg": "x\n"})


def test_prepare_rejects_non_text_payload(project):
    with pytest.raises(PatchError):
        _verifier(project).prepare({"calculator.py": b"bytes"})  # type: ignore[dict-item]


def test_prepare_rejects_binary_file(project):
    (project / "blob.bin").write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(PatchError):
        _verifier(project).prepare({"blob.bin": "text\n"})


# ------------------------------------------------------------------ verify
def test_verify_success_does_not_touch_tree(project):
    verifier = _verifier(project, runner=_ok_runner)
    result = verifier.verify({"calculator.py": FIXED})
    assert result.ok is True
    assert result.applied is False
    assert result.returncode == 0
    assert result.changed_files == ("calculator.py",)
    assert (project / "calculator.py").read_text(encoding="utf-8") == ORIGINAL


def test_verify_failure_reports_details(project):
    verifier = _verifier(project, runner=_fail_runner)
    result = verifier.verify({"calculator.py": FIXED})
    assert result.ok is False
    assert result.applied is False
    assert result.returncode == 1
    assert "1 failed" in result.output
    assert result.reason.startswith("tests failed")


def test_verify_runs_inside_the_sandbox_and_sees_edits(project):
    seen = {}

    def runner(argv, cwd, timeout):
        seen["cwd"] = Path(cwd)
        seen["content"] = (Path(cwd) / "calculator.py").read_text(encoding="utf-8")
        seen["root_content"] = (project / "calculator.py").read_text(encoding="utf-8")
        return 0, "ok"

    result = _verifier(project, runner=runner).verify({"calculator.py": FIXED})
    assert result.ok
    assert seen["cwd"] != project
    assert seen["content"] == FIXED
    assert seen["root_content"] == ORIGINAL


def test_verify_copies_project_structure(project):
    listing = {}

    def runner(argv, cwd, timeout):
        listing["names"] = sorted(p.relative_to(cwd).as_posix()
                                  for p in Path(cwd).rglob("*") if p.is_file())
        return 0, "ok"

    _verifier(project, runner=runner).verify({"calculator.py": FIXED})
    assert "pkg/mod.py" in listing["names"]
    assert "test_whisp_383_fix_verifier.py" not in listing["names"]


def test_verify_excludes_ignored_directories(project):
    (project / "__pycache__").mkdir()
    (project / "__pycache__" / "junk.pyc").write_bytes(b"\x00")
    seen = {}

    def runner(argv, cwd, timeout):
        seen["cache_exists"] = (Path(cwd) / "__pycache__").exists()
        return 0, "ok"

    _verifier(project, runner=runner).verify({"calculator.py": FIXED})
    assert seen["cache_exists"] is False


def test_verify_timeout_is_reported(project):
    def slow_runner(argv, cwd, timeout):
        return 124, f"timed out after {timeout}s"

    result = _verifier(project, runner=slow_runner).verify({"calculator.py": FIXED})
    assert result.ok is False
    assert result.returncode == 124
    assert "timed out" in result.output


def test_real_subprocess_success(project):
    verifier = FixVerifier(
        project, [sys.executable, "-c", "print('real run ok')"], timeout=60
    )
    result = verifier.verify({"calculator.py": FIXED})
    assert result.ok is True
    assert "real run ok" in result.output


def test_real_subprocess_failure(project):
    verifier = FixVerifier(
        project, [sys.executable, "-c", "import sys; sys.exit(7)"], timeout=60
    )
    result = verifier.verify({"calculator.py": FIXED})
    assert result.ok is False
    assert result.returncode == 7


def test_real_timeout_kills_command(project):
    verifier = FixVerifier(
        project,
        [sys.executable, "-c", "import time; time.sleep(30)"],
        timeout=0.6,
    )
    started = time.time()
    result = verifier.verify({"calculator.py": FIXED})
    assert result.ok is False
    assert result.returncode == 124
    assert time.time() - started < 15


def test_verify_requires_changes(project):
    with pytest.raises(FixVerificationError):
        _verifier(project, runner=_ok_runner).verify({})


def test_keep_sandbox_preserves_directory(project):
    verifier = _verifier(project, runner=_ok_runner)
    result = verifier.verify({"calculator.py": FIXED}, keep_sandbox=True)
    assert result.sandbox is not None
    sandbox = Path(result.sandbox)
    assert sandbox.is_dir()
    assert (sandbox / "calculator.py").read_text(encoding="utf-8") == FIXED
    verifier.__class__  # keep reference; cleanup below
    import shutil

    shutil.rmtree(sandbox, ignore_errors=True)


# ------------------------------------------------------------------ apply
def test_apply_verified_lands_edits_on_success(project):
    verifier = _verifier(project, runner=_ok_runner)
    result = verifier.apply_verified({"calculator.py": FIXED})
    assert result.ok is True and result.applied is True
    assert (project / "calculator.py").read_text(encoding="utf-8") == FIXED
    stored = Path(result.backups["calculator.py"])
    assert stored.read_text(encoding="utf-8") == ORIGINAL


def test_apply_verified_refuses_on_failure(project):
    verifier = _verifier(project, runner=_fail_runner)
    result = verifier.apply_verified({"calculator.py": FIXED})
    assert result.ok is False and result.applied is False
    assert (project / "calculator.py").read_text(encoding="utf-8") == ORIGINAL


def test_apply_is_atomic_no_temp_files_left(project):
    verifier = _verifier(project, runner=_ok_runner)
    verifier.apply_verified({"calculator.py": FIXED})
    leftovers = list(project.glob(".fix-*"))
    assert leftovers == []


def test_apply_creates_new_file_when_allowed(project):
    verifier = _verifier(project, runner=_ok_runner)
    result = verifier.apply_verified(
        {"pkg/new_mod.py": "VALUE = 2\n"}, allow_new_files=True
    )
    assert result.ok and result.applied
    assert (project / "pkg" / "new_mod.py").read_text(encoding="utf-8") == "VALUE = 2\n"
    assert result.backups == {}


def test_explicit_backup_dir_is_used(project, tmp_path):
    target = tmp_path / "backups"
    verifier = _verifier(project, runner=_ok_runner)
    result = verifier.apply_verified({"calculator.py": FIXED}, backup_dir=target)
    assert (target / "calculator.py").read_text(encoding="utf-8") == ORIGINAL
    assert result.backups["calculator.py"] == str((target / "calculator.py").resolve())


def test_revert_restores_backup(project):
    verifier = _verifier(project, runner=_ok_runner)
    result = verifier.apply_verified({"calculator.py": FIXED})
    assert verifier.revert(result) == ["calculator.py"]
    assert (project / "calculator.py").read_text(encoding="utf-8") == ORIGINAL


def test_revert_requires_applied_result(project):
    result = _verifier(project, runner=_ok_runner).verify({"calculator.py": FIXED})
    with pytest.raises(FixVerificationError):
        _verifier(project).revert(result)


def test_no_partial_apply_when_one_edit_invalid(project):
    verifier = _verifier(project, runner=_ok_runner)
    with pytest.raises(PatchError):
        verifier.apply_verified(
            {"calculator.py": FIXED, "missing.py": "x\n"}
        )
    assert (project / "calculator.py").read_text(encoding="utf-8") == ORIGINAL


def test_guarded_apply_wrapper(project):
    result = guarded_apply(
        project,
        {"calculator.py": FIXED},
        [sys.executable, "-c", "pass"],
        timeout=60,
    )
    assert result.ok and result.applied
    assert "a + b" in (project / "calculator.py").read_text(encoding="utf-8")


# ------------------------------------------------------------------ misc
def test_propose_diff_uses_file_content(project):
    diff = "@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a * b\n+    return a + b\n"
    change = _verifier(project).propose_diff("calculator.py", diff)
    assert isinstance(change, FileChange)
    assert change.text == FIXED


def test_propose_diff_missing_file_rejected(project):
    with pytest.raises(PatchError):
        _verifier(project).propose_diff("nope.py", "@@ -1,1 +1,1 @@\n-a\n+b\n")


def test_empty_command_rejected(project):
    with pytest.raises(ValueError):
        FixVerifier(project, "")


def test_non_directory_root_rejected(project):
    with pytest.raises(NotADirectoryError):
        FixVerifier(project / "calculator.py", [sys.executable, "-c", "pass"])


def test_bad_timeout_rejected(project):
    with pytest.raises(ValueError):
        FixVerifier(project, [sys.executable, "-c", "pass"], timeout=0)


def test_summary_mentions_state(project):
    result = _verifier(project, runner=_fail_runner).verify({"calculator.py": FIXED})
    assert "failed" in result.summary()
    assert "not applied" in result.summary()


def test_result_failed_property(project):
    result = _verifier(project, runner=_ok_runner).verify({"calculator.py": FIXED})
    assert result.failed is False


# ------------------------------------------------------------------ entry point
def test_module_runs_and_reports_pass_token():
    proc = subprocess.run(
        [sys.executable, "-m", "whisper_lang.tools.fix_verifier"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    assert PASS_TOKEN in proc.stdout
    assert "broken fix: failed" in proc.stdout
    assert "good fix: passed" in proc.stdout
