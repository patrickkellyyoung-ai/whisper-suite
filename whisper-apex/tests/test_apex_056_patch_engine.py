# APEX-056: structured contextual patch engine tests.
#
# Acceptance: parse and apply unified diffs and hunk patches with strict
# context verification - modifies only the intended regions, rejects
# mismatched hunks, applies multi-file diffs atomically, handles
# create/delete and reverse application, and patches a real repository
# file byte-for-byte outside the edited region.
#
# Run: python tests/test_apex_056_patch_engine.py
from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.coding.patch_engine import (  # noqa: E402
    PatchError,
    apply_hunks,
    apply_patch,
    main,
    parse_unified_diff,
)

MODULE = "apex/coding/patch_engine.py"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="")
    return path


def ten_line_file() -> list[str]:
    return [f"line{i}" for i in range(1, 11)]


def two_hunk_diff(rel: str = "src/app.py") -> str:
    return "\n".join([
        f"--- a/{rel}",
        f"+++ b/{rel}",
        "@@ -4,3 +4,3 @@ def middle():",
        " line4",
        "-line5",
        "+LINE5",
        " line6",
        "@@ -9,2 +9,2 @@",
        " line9",
        "-line10",
        "+LINE10",
        "",
    ])


# ---------------------------------------------------------------------------
def test_parse_multi_file_diff_structure():
    diff = "\n".join([
        "diff --git a/a.py b/a.py",
        "index 1111111..2222222 100644",
        "--- a/a.py",
        "+++ b/a.py",
        "@@ -1,2 +1,2 @@ class A:",
        " keep",
        "-old",
        "+new",
        "diff --git a/sub/b.py b/sub/b.py",
        "new file mode 100644",
        "--- /dev/null",
        "+++ b/sub/b.py",
        "@@ -0,0 +1,2 @@",
        "+first",
        "+second",
        "",
    ])
    parsed = parse_unified_diff(diff)
    assert [p.target for p in parsed] == ["a.py", "sub/b.py"], [p.target for p in parsed]

    first, second = parsed
    assert first.old_path == "a.py" and first.new_path == "a.py"
    assert len(first.hunks) == 1
    hunk = first.hunks[0]
    assert (hunk.old_start, hunk.old_count, hunk.new_start, hunk.new_count) == (1, 2, 1, 2)
    assert hunk.section == " class A:"
    assert hunk.old_block() == ["keep", "old"]
    assert hunk.new_block() == ["keep", "new"]

    assert second.is_new is True and second.target == "sub/b.py"
    assert second.hunks[0].new_block() == ["first", "second"]
    assert first.is_new is False and first.is_delete is False


def test_parse_rejects_lying_counts_and_malformed_headers():
    bad_count = "--- a/x\n+++ b/x\n@@ -1,3 +1,3 @@\n keep\n-old\n+new\n"
    try:
        parse_unified_diff(bad_count)
    except PatchError as exc:
        assert exc.code == "HUNK_COUNT_ERROR", exc.code
        assert "counts say" in exc.message, exc.message
    else:
        raise AssertionError("lying hunk counts were accepted")

    try:
        parse_unified_diff("--- a/x\n+++ b/x\n@@ nonsense @@\n keep\n")
    except PatchError as exc:
        assert exc.code == "PARSE_ERROR"
    else:
        raise AssertionError("malformed hunk header was accepted")

    try:
        parse_unified_diff("--- a/old.py\n+++ b/new.py\n@@ -1,1 +1,1 @@\n-a\n+b\n")
    except PatchError as exc:
        assert exc.code == "UNSUPPORTED_DIFF"
    else:
        raise AssertionError("rename diff was accepted")


def test_apply_modifies_only_intended_regions():
    original = ten_line_file()
    patched, offsets = apply_hunks(original, parse_unified_diff(two_hunk_diff())[0].hunks,
                                   path="src/app.py")
    assert offsets == [0, 0], offsets
    assert patched == ["line1", "line2", "line3", "line4", "LINE5", "line6",
                       "line7", "line8", "line9", "LINE10"], patched
    # Only the two edited lines changed; every other line is untouched.
    changed = [(a, b) for a, b in zip(original, patched) if a != b]
    assert changed == [("line5", "LINE5"), ("line10", "LINE10")], changed
    assert len(patched) == len(original)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        target = write(root, "src/app.py", "\n".join(original) + "\n")
        bystander = write(root, "src/other.py", "untouched\n")
        before_bystander = sha(bystander)
        result = apply_patch(root, two_hunk_diff())
        after = target.read_text(encoding="utf-8")
        assert after == "\n".join(patched) + "\n", after
        assert result.files[0].status == "modified"
        assert result.files[0].hunks == 2 and result.files[0].offsets == [0, 0]
        assert (result.files[0].lines_before, result.files[0].lines_after) == (10, 10)
        assert result.files[0].sha_before == hashlib.sha256(
            ("\n".join(original) + "\n").encode()).hexdigest()
        assert result.files[0].sha_after == sha(target)
        assert sha(bystander) == before_bystander, "unrelated file was modified"


def test_reject_mismatched_hunk_leaves_tree_untouched():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        good = write(root, "a.py", "keep\nold\n")
        bad = write(root, "b.py", "totally different content\n")
        good_before, bad_before = sha(good), sha(bad)
        diff = "\n".join([
            "--- a/a.py", "+++ b/a.py", "@@ -1,2 +1,2 @@",
            " keep", "-old", "+new",
            "--- a/b.py", "+++ b/b.py", "@@ -1,1 +1,1 @@",
            "-expected line", "+replacement", "",
        ])
        try:
            apply_patch(root, diff)
        except PatchError as exc:
            assert exc.code == "CONTEXT_MISMATCH", exc.code
            assert exc.path == "b.py", exc.path
            assert "not found" in exc.message
        else:
            raise AssertionError("mismatched hunk was applied")
        # Atomic: the first, valid file section must not have been written.
        assert sha(good) == good_before, "valid section written before rejection"
        assert sha(bad) == bad_before


def test_create_and_delete_files():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        doomed = write(root, "pkg/old.py", "one\ntwo\n")
        create = "\n".join([
            "--- /dev/null", "+++ b/pkg/new.py", "@@ -0,0 +1,3 @@",
            "+alpha", "+beta", "+gamma", "",
        ])
        result = apply_patch(root, create)
        created = root / "pkg/new.py"
        assert created.is_file()
        assert created.read_text(encoding="utf-8") == "alpha\nbeta\ngamma\n"
        assert result.files[0].status == "created"
        assert result.files[0].sha_before is None

        delete = "\n".join([
            "--- a/pkg/old.py", "+++ /dev/null", "@@ -1,2 +0,0 @@",
            "-one", "-two", "",
        ])
        result = apply_patch(root, delete)
        assert not doomed.exists()
        assert result.files[0].status == "deleted"
        assert result.files[0].sha_after is None

        # Deleting a missing file is refused rather than silently skipped.
        try:
            apply_patch(root, delete)
        except PatchError as exc:
            assert exc.code == "MISSING_FILE", exc.code
        else:
            raise AssertionError("deleting a missing file was accepted")


def test_reverse_application_restores_original():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        original = "\n".join(ten_line_file()) + "\n"
        target = write(root, "src/app.py", original)
        apply_patch(root, two_hunk_diff())
        assert target.read_text(encoding="utf-8") != original
        back = apply_patch(root, two_hunk_diff(), reverse=True)
        assert back.reversed is True
        assert target.read_text(encoding="utf-8") == original
        assert sha(target) == hashlib.sha256(original.encode("utf-8")).hexdigest()


def test_path_traversal_and_dry_run():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        write(root, "inside.txt", "x\n")
        escape = "\n".join(["--- /dev/null", "+++ b/../escape.txt", "@@ -0,0 +1,1 @@",
                            "+pwned", ""])
        try:
            apply_patch(root, escape)
        except PatchError as exc:
            assert exc.code == "PATH_ESCAPE", exc.code
        else:
            raise AssertionError("path traversal was allowed")
        assert not (root.parent / "escape.txt").exists()

        target = write(root, "dry.py", "old\n")
        before = sha(target)
        result = apply_patch(root, "\n".join(["--- a/dry.py", "+++ b/dry.py",
                                             "@@ -1,1 +1,1 @@", "-old", "+new", ""]),
                             dry_run=True)
        assert result.dry_run is True and result.files[0].status == "modified"
        assert sha(target) == before, "dry run wrote to disk"


def test_patch_real_repository_file():
    source = ROOT / "apex/coding/repo_scan.py"
    original = source.read_text(encoding="utf-8")
    lines = original.splitlines()
    context = lines[:3]
    inserted = "# apex-056 patch verification marker"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        copy = write(root, "apex/coding/repo_scan.py", original)
        diff = "\n".join([
            "--- a/apex/coding/repo_scan.py",
            "+++ b/apex/coding/repo_scan.py",
            f"@@ -1,{len(context)} +1,{len(context) + 1} @@",
            f"+{inserted}",
            *[f" {line}" for line in context],
            "",
        ])
        result = apply_patch(root, diff)
        text = copy.read_text(encoding="utf-8")
        assert text.splitlines() == [inserted] + lines
        assert text.endswith("\n" if original.endswith("\n") else "")
        assert result.files[0].lines_before == len(lines)
        assert result.files[0].lines_after == len(lines) + 1
        # Compiles after patching: the edit is syntactically safe.
        compile(text, str(copy), "exec")
        # Revert with the same diff reversed and confirm the original bytes.
        apply_patch(root, diff, reverse=True)
        assert copy.read_text(encoding="utf-8") == original


def test_cli_dry_run_and_reject_exit_codes():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        target = write(root, "cli.py", "alpha\nbeta\n")
        patch_file = root / "change.diff"
        patch_file.write_text("\n".join(["--- a/cli.py", "+++ b/cli.py",
                                         "@@ -1,2 +1,2 @@", " alpha", "-beta",
                                         "+BETA", ""]), encoding="utf-8")
        before = sha(target)
        assert main([str(patch_file), "--root", str(root), "--dry-run"]) == 0
        assert sha(target) == before
        assert main([str(patch_file), "--root", str(root)]) == 0
        assert target.read_text(encoding="utf-8") == "alpha\nBETA\n"
        assert main([str(patch_file), "--root", str(root)]) == 1  # context now stale
        assert target.read_text(encoding="utf-8") == "alpha\nBETA\n"


def test_module_runs_as_script():
    proc = subprocess.run([sys.executable, str(ROOT / MODULE), "--help"],
                          capture_output=True, text=True, cwd=str(ROOT))
    assert proc.returncode == 0, proc.stderr
    assert "--dry-run" in proc.stdout and "--reverse" in proc.stdout


test_parse_multi_file_diff_structure()
test_parse_rejects_lying_counts_and_malformed_headers()
test_apply_modifies_only_intended_regions()
test_reject_mismatched_hunk_leaves_tree_untouched()
test_create_and_delete_files()
test_reverse_application_restores_original()
test_path_traversal_and_dry_run()
test_patch_real_repository_file()
test_cli_dry_run_and_reject_exit_codes()
test_module_runs_as_script()

print("APEX-056 PASS: diffs parse strictly, apply only intended regions, reject mismatches atomically")
print("APEX056_PATCH_ENGINE_OK")
