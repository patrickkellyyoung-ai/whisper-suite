"""WHISP-673 acceptance: zero-trust package extraction.

Run: python -m pytest tests/v10/test_whisp_673_safe_extract.py -q
"""
from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.pkg.safe_extract import (  # noqa: E402
    DEFAULT_POLICY, PASS_TOKEN, ExtractionError, ExtractionPolicy, ExtractedFile,
    ExtractionReport, extract_dir, extract_zip, normalize_entry, preflight, verify_tree,
)

MODULE = ROOT / "whisper_lang" / "pkg" / "safe_extract.py"

GOOD_ENTRIES = {
    "whisper.toml": b'[package]\nname = "good"\nversion = "1.0.0"\nentry = "main.wh"\n',
    "main.wh": b"fn main():\n    print(1)\n",
    "lib/helper.wh": b"fn helper():\n    return 2\n",
}


def make_zip(path: Path, entries: dict[str, bytes],
             symlinks: dict[str, str] | None = None) -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
        for name, target in (symlinks or {}).items():
            info = zipfile.ZipInfo(name)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, target)
    return path


def expect_refusal(tmp_path: Path, entries: dict[str, bytes], label: str = "bad") -> list[str]:
    archive = make_zip(tmp_path / f"{label}.zip", entries)
    with pytest.raises(ExtractionError) as exc:
        extract_zip(archive, tmp_path / "out" / label)
    return exc.value.problems


# --- normalisation: accepted names --------------------------------------------

@pytest.mark.parametrize("name,expected", [
    ("main.wh", "main.wh"),
    ("lib/helper.wh", "lib/helper.wh"),
    ("./lib//helper.wh", "lib/helper.wh"),
    ("lib\\helper.wh", "lib/helper.wh"),
    ("a/b/c/d.wh", "a/b/c/d.wh"),
    (".config/settings.wh", ".config/settings.wh"),
    ("my file.wh", "my file.wh"),
])
def test_normalize_accepts_safe_names(name, expected):
    assert normalize_entry(name) == expected


# --- normalisation: hostile names ---------------------------------------------

@pytest.mark.parametrize("name", [
    "../evil.wh",
    "pkg/../../evil.wh",
    "..",
    "pkg/..",
    "/etc/passwd",
    "//host/share/evil.wh",
    "\\\\host\\share\\evil.wh",
    "C:/Windows/evil.wh",
    "c:evil.wh",
    "main.wh:hidden",
    "CON",
    "CON.wh",
    "nul.txt",
    "COM1.wh",
    "LPT9/x.wh",
    "pkg.",
    "pkg ",
    "bad\x00name.wh",
    "",
    "./",
])
def test_normalize_rejects_hostile_names(name):
    with pytest.raises(ExtractionError):
        normalize_entry(name)


def test_normalize_lists_a_reason():
    with pytest.raises(ExtractionError) as exc:
        normalize_entry("../evil.wh")
    assert "ZipSlip" in exc.value.problems[0]


# --- clean extraction ---------------------------------------------------------

def test_clean_archive_extracts_every_file(tmp_path: Path):
    archive = make_zip(tmp_path / "good.zip", GOOD_ENTRIES)
    report = extract_zip(archive, tmp_path / "install")
    assert sorted(report.names()) == sorted(GOOD_ENTRIES)
    for name in GOOD_ENTRIES:
        assert (tmp_path / "install" / name).is_file()


def test_clean_archive_reports_sizes_and_hashes(tmp_path: Path):
    archive = make_zip(tmp_path / "good.zip", GOOD_ENTRIES)
    report = extract_zip(archive, tmp_path / "install")
    by_name = {f.name: f for f in report.files}
    assert by_name["main.wh"].size == len(GOOD_ENTRIES["main.wh"])
    assert by_name["main.wh"].sha256 == hashlib.sha256(GOOD_ENTRIES["main.wh"]).hexdigest()
    assert report.total_bytes == sum(len(v) for v in GOOD_ENTRIES.values())
    assert report.tree_sha256.startswith("sha256:")


def test_clean_extraction_is_byte_exact(tmp_path: Path):
    archive = make_zip(tmp_path / "good.zip", GOOD_ENTRIES)
    extract_zip(archive, tmp_path / "install")
    assert (tmp_path / "install" / "main.wh").read_bytes() == GOOD_ENTRIES["main.wh"]


def test_verify_tree_accepts_fresh_install(tmp_path: Path):
    archive = make_zip(tmp_path / "good.zip", GOOD_ENTRIES)
    report = extract_zip(archive, tmp_path / "install")
    assert verify_tree(tmp_path / "install", report) == []


def test_verify_tree_detects_post_install_edit(tmp_path: Path):
    archive = make_zip(tmp_path / "good.zip", GOOD_ENTRIES)
    report = extract_zip(archive, tmp_path / "install")
    (tmp_path / "install" / "main.wh").write_bytes(b"tampered")
    problems = verify_tree(tmp_path / "install", report)
    assert any("main.wh checksum mismatch" in p for p in problems)


def test_verify_tree_detects_deleted_file(tmp_path: Path):
    archive = make_zip(tmp_path / "good.zip", GOOD_ENTRIES)
    report = extract_zip(archive, tmp_path / "install")
    (tmp_path / "install" / "lib" / "helper.wh").unlink()
    assert any("missing file" in p for p in verify_tree(tmp_path / "install", report))


def test_verify_tree_detects_missing_tree(tmp_path: Path):
    report = ExtractionReport(dest=tmp_path / "gone", files=[])
    assert verify_tree(tmp_path / "gone", report)


def test_extraction_replaces_previous_install(tmp_path: Path):
    dest = tmp_path / "install"
    extract_zip(make_zip(tmp_path / "one.zip", {"a.wh": b"1"}), dest)
    extract_zip(make_zip(tmp_path / "two.zip", {"b.wh": b"2"}), dest)
    assert sorted(p.name for p in dest.iterdir()) == ["b.wh"]


# --- ZipSlip / path escapes ---------------------------------------------------

def test_zipslip_is_refused(tmp_path: Path):
    assert expect_refusal(tmp_path, {"../evil.wh": b"x"}, "slip")


def test_nested_zipslip_is_refused(tmp_path: Path):
    assert expect_refusal(tmp_path, {"pkg/../../evil.wh": b"x"}, "deep")


def test_absolute_entry_is_refused(tmp_path: Path):
    assert expect_refusal(tmp_path, {"/etc/passwd": b"x"}, "abs")


def test_drive_letter_entry_is_refused(tmp_path: Path):
    assert expect_refusal(tmp_path, {"C:/Windows/evil.wh": b"x"}, "drive")


def test_unc_entry_is_refused(tmp_path: Path):
    assert expect_refusal(tmp_path, {"\\\\host\\share\\evil.wh": b"x"}, "unc")


def test_ads_entry_is_refused(tmp_path: Path):
    assert expect_refusal(tmp_path, {"main.wh:hidden": b"x"}, "ads")


def test_device_name_entry_is_refused(tmp_path: Path):
    assert expect_refusal(tmp_path, {"CON.wh": b"x"}, "dev")


def test_refused_archive_writes_nothing(tmp_path: Path):
    archive = make_zip(tmp_path / "slip.zip", {"../evil.wh": b"x"})
    out = tmp_path / "safe_zone"
    with pytest.raises(ExtractionError):
        extract_zip(archive, out / "pkg")
    assert not (tmp_path / "evil.wh").exists()
    assert not (out / "pkg").exists()
    assert not (tmp_path / "safe_zone" / "evil.wh").exists()


def test_refused_archive_leaves_no_staging_dir(tmp_path: Path):
    archive = make_zip(tmp_path / "slip.zip", {"../evil.wh": b"x"})
    with pytest.raises(ExtractionError):
        extract_zip(archive, tmp_path / "out" / "pkg")
    staging = list((tmp_path / "out").glob(".whisper-extract-*"))
    assert staging == []


# --- symlinks -----------------------------------------------------------------

def test_symlink_entry_refused_by_default(tmp_path: Path):
    archive = make_zip(tmp_path / "link.zip", {}, {"link.wh": "main.wh"})
    with pytest.raises(ExtractionError) as exc:
        extract_zip(archive, tmp_path / "out")
    assert any("symlink" in p for p in exc.value.problems)


def test_symlink_escape_refused_when_allowed(tmp_path: Path):
    archive = make_zip(tmp_path / "link.zip", {}, {"link.wh": "../../escape.wh"})
    with pytest.raises(ExtractionError) as exc:
        extract_zip(archive, tmp_path / "out",
                    ExtractionPolicy(allow_symlinks=True))
    assert any("escape" in p or "symlink" in p for p in exc.value.problems)


def test_absolute_symlink_target_refused(tmp_path: Path):
    target = "/etc/passwd" if os.name != "nt" else "C:\\Windows\\win.ini"
    archive = make_zip(tmp_path / "link.zip", {}, {"link.wh": target})
    with pytest.raises(ExtractionError):
        extract_zip(archive, tmp_path / "out", ExtractionPolicy(allow_symlinks=True))


def test_internal_symlink_allowed_when_policy_permits(tmp_path: Path):
    archive = make_zip(tmp_path / "link.zip", {"main.wh": b"fn main():\n    print(1)\n"},
                       {"alias.wh": "main.wh"})
    try:
        report = extract_zip(archive, tmp_path / "out",
                             ExtractionPolicy(allow_symlinks=True))
    except ExtractionError as exc:  # Windows without symlink privilege
        if "cannot create symlink" in str(exc):
            pytest.skip("platform does not permit symlink creation")
        raise
    assert (tmp_path / "out" / "alias.wh").is_symlink()
    assert "alias.wh" in report.names()


# --- size bombs ---------------------------------------------------------------

def test_oversized_file_refused(tmp_path: Path):
    archive = make_zip(tmp_path / "big.zip", {"big.bin": b"a" * 5000})
    with pytest.raises(ExtractionError) as exc:
        extract_zip(archive, tmp_path / "out", ExtractionPolicy(max_file_bytes=1024))
    assert any("per-file limit" in p for p in exc.value.problems)


def test_total_size_cap_refused(tmp_path: Path):
    archive = make_zip(tmp_path / "many.zip", {"a.bin": b"a" * 4000, "b.bin": b"b" * 4000})
    with pytest.raises(ExtractionError) as exc:
        extract_zip(archive, tmp_path / "out", ExtractionPolicy(max_total_bytes=5000))
    assert any("expands to" in p for p in exc.value.problems)


def test_file_count_cap_refused(tmp_path: Path):
    entries = {f"f{i}.wh": b"x" for i in range(10)}
    archive = make_zip(tmp_path / "count.zip", entries)
    with pytest.raises(ExtractionError) as exc:
        extract_zip(archive, tmp_path / "out", ExtractionPolicy(max_files=3))
    assert any("policy allows" in p for p in exc.value.problems)


def test_compression_ratio_bomb_refused(tmp_path: Path):
    archive = make_zip(tmp_path / "ratio.zip", {"zeros.bin": b"\0" * (512 * 1024)})
    with pytest.raises(ExtractionError) as exc:
        extract_zip(archive, tmp_path / "out", ExtractionPolicy(max_ratio=5))
    assert any("size bomb" in p for p in exc.value.problems)


def test_clean_archive_passes_ratio_guard(tmp_path: Path):
    assert preflight(make_zip(tmp_path / "good.zip", GOOD_ENTRIES)) == []


def test_preflight_reports_without_writing(tmp_path: Path):
    archive = make_zip(tmp_path / "slip.zip", {"../evil.wh": b"x"})
    problems = preflight(archive)
    assert problems
    assert not (tmp_path / "evil.wh").exists()


def test_preflight_missing_archive(tmp_path: Path):
    assert preflight(tmp_path / "absent.zip")


def test_preflight_corrupt_archive(tmp_path: Path):
    bad = tmp_path / "corrupt.zip"
    bad.write_bytes(b"PK\x03\x04not really a zip")
    assert preflight(bad)


def test_crc_corruption_refused(tmp_path: Path):
    # ZIP_STORED keeps the payload literal, so flipping a byte really does
    # break the CRC instead of corrupting the deflate stream.
    archive = tmp_path / "crc.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("main.wh", b"fn main():\n    print(1)\n")
    data = bytearray(archive.read_bytes())
    index = data.find(b"print(1)")
    assert index > 0
    data[index:index + 1] = b"X"
    archive.write_bytes(bytes(data))
    with pytest.raises(ExtractionError) as exc:
        extract_zip(archive, tmp_path / "out")
    assert any("CRC" in p for p in exc.value.problems)


# --- duplicates / collisions --------------------------------------------------

def test_duplicate_normalised_entries_refused(tmp_path: Path):
    archive = make_zip(tmp_path / "dup.zip", {"a/b.wh": b"1", "a/./b.wh": b"2"})
    with pytest.raises(ExtractionError) as exc:
        extract_zip(archive, tmp_path / "out")
    assert any("duplicate" in p or "colliding" in p for p in exc.value.problems)


def test_case_collision_refused(tmp_path: Path):
    archive = make_zip(tmp_path / "case.zip", {"README": b"1", "readme": b"2"})
    with pytest.raises(ExtractionError) as exc:
        extract_zip(archive, tmp_path / "out")
    assert any("colliding" in p for p in exc.value.problems)


# --- archive checksum ---------------------------------------------------------

def test_expected_checksum_match_accepted(tmp_path: Path):
    archive = make_zip(tmp_path / "good.zip", GOOD_ENTRIES)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    report = extract_zip(archive, tmp_path / "out", expected_sha256=digest)
    assert report.files
    assert extract_zip(archive, tmp_path / "out2",
                       expected_sha256="sha256:" + digest).files


def test_expected_checksum_mismatch_refused(tmp_path: Path):
    archive = make_zip(tmp_path / "good.zip", GOOD_ENTRIES)
    with pytest.raises(ExtractionError) as exc:
        extract_zip(archive, tmp_path / "out", expected_sha256="0" * 64)
    assert any("checksum mismatch" in p for p in exc.value.problems)
    assert not (tmp_path / "out").exists()


def test_missing_archive_refused(tmp_path: Path):
    with pytest.raises(ExtractionError):
        extract_zip(tmp_path / "absent.zip", tmp_path / "out")


# --- local directory copy -----------------------------------------------------

def test_extract_dir_copies_tree(tmp_path: Path):
    src = tmp_path / "src"
    (src / "lib").mkdir(parents=True)
    (src / "main.wh").write_bytes(b"fn main():\n    print(1)\n")
    (src / "lib" / "helper.wh").write_bytes(b"fn h():\n    return 1\n")
    report = extract_dir(src, tmp_path / "out")
    assert sorted(report.names()) == ["lib/helper.wh", "main.wh"]
    assert (tmp_path / "out" / "main.wh").read_bytes() == b"fn main():\n    print(1)\n"
    assert verify_tree(tmp_path / "out", report) == []


def test_extract_dir_skips_pycache(tmp_path: Path):
    src = tmp_path / "src"
    (src / "__pycache__").mkdir(parents=True)
    (src / "main.wh").write_bytes(b"x")
    (src / "__pycache__" / "main.wh.pyc").write_bytes(b"\x00junk")
    report = extract_dir(src, tmp_path / "out")
    assert report.names() == ["main.wh"]


def test_extract_dir_refuses_symlink(tmp_path: Path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "main.wh").write_bytes(b"x")
    link = src / "alias.wh"
    try:
        link.symlink_to("main.wh")
    except (OSError, NotImplementedError):
        pytest.skip("platform does not permit symlink creation")
    with pytest.raises(ExtractionError) as exc:
        extract_dir(src, tmp_path / "out")
    assert any("symlink" in p for p in exc.value.problems)


def test_extract_dir_enforces_limits(tmp_path: Path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "big.bin").write_bytes(b"a" * 2000)
    with pytest.raises(ExtractionError):
        extract_dir(src, tmp_path / "out", ExtractionPolicy(max_file_bytes=100))


def test_extract_dir_missing_source(tmp_path: Path):
    with pytest.raises(ExtractionError):
        extract_dir(tmp_path / "nope", tmp_path / "out")


# --- policy validation --------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    {"max_files": 0}, {"max_file_bytes": -1}, {"max_total_bytes": 0}, {"max_ratio": 0},
])
def test_policy_rejects_nonsense_limits(kwargs):
    with pytest.raises(ValueError):
        ExtractionPolicy(**kwargs)


def test_default_policy_has_sane_limits():
    assert DEFAULT_POLICY.max_files == 2_000
    assert DEFAULT_POLICY.allow_symlinks is False
    assert DEFAULT_POLICY.max_ratio >= 100


def test_extracted_file_roundtrips_to_dict():
    entry = ExtractedFile("a.wh", 3, "abc")
    assert entry.to_dict() == {"name": "a.wh", "size": 3, "sha256": "abc"}


def test_report_to_dict_lists_files(tmp_path: Path):
    archive = make_zip(tmp_path / "good.zip", GOOD_ENTRIES)
    report = extract_zip(archive, tmp_path / "out")
    payload = report.to_dict()
    assert payload["total_bytes"] == report.total_bytes
    assert len(payload["files"]) == len(GOOD_ENTRIES)


# --- CLI ----------------------------------------------------------------------

def test_pass_token_constant():
    assert PASS_TOKEN == "WHISP-673 PASS"


def test_cli_self_check_passes():
    proc = subprocess.run([sys.executable, str(MODULE)], capture_output=True,
                          text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr
    assert PASS_TOKEN in proc.stdout
    assert "FAIL" not in proc.stdout
    assert proc.stdout.count("PASS") >= 14


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
