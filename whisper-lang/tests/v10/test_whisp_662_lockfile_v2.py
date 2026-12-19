"""WHISP-662 acceptance: reproducible ``whisper.lock`` v2 + SHA-256 integrity.

Run: python -m pytest tests/v10/test_whisp_662_lockfile_v2.py -q
Or:  python tests/v10/test_whisp_662_lockfile_v2.py   (prints WHISP-662 PASS)
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.pkg.lockfile_v2 import (  # noqa: E402
    LOCKFILE_NAME, LOCKFILE_VERSION, PASS_TOKEN, IntegrityError, LockEntry,
    Lockfile, LockfileFormatError, build, canonical_entry, compute_lock_digest,
    diff, hash_file, hash_tree, parse, read, render, verify, verify_or_raise,
    write,
)
from whisper_lang.pkg.manifest import Manifest, parse_manifest  # noqa: E402

MODULE_PATH = ROOT / "whisper_lang" / "pkg" / "lockfile_v2.py"


# --- fixtures -----------------------------------------------------------------

def make_package(root: Path, name: str, version: str, body: str) -> Path:
    pkg = root / "pkgs" / name
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / f"{name}.wh").write_text(body, encoding="utf-8", newline="\n")
    (pkg / "whisper.toml").write_text(
        f'[package]\nname = "{name}"\nversion = "{version}"\n'
        f'entry = "{name}.wh"\nkind = "console"\n', encoding="utf-8", newline="\n")
    return pkg


def make_manifest(deps: dict[str, str]) -> Manifest:
    body = "".join(f'{k} = "{v}"\n' for k, v in deps.items())
    return parse_manifest('[package]\nname = "demo"\nversion = "1.0.0"\n'
                          'entry = "demo.wh"\n[dependencies]\n' + body)


REGISTRY = {"alpha": {"1.2.0": {"beta": "^0.4.0"}}, "beta": {"0.4.2": {}}}


@pytest.fixture()
def workspace(tmp_path: Path):
    alpha = make_package(tmp_path, "alpha", "1.2.0", "fn main():\n    print(1)\n")
    beta = make_package(tmp_path, "beta", "0.4.2", "fn main():\n    print(2)\n")
    manifest = make_manifest({"alpha": "^1.0.0", "beta": "~0.4.0"})
    roots = {"alpha": alpha, "beta": beta}
    lock = build(manifest, REGISTRY, roots)
    return {"root": tmp_path, "manifest": manifest, "roots": roots, "lock": lock}


# --- checksums ----------------------------------------------------------------

def test_hash_file_matches_hashlib(tmp_path: Path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"whisper-lang")
    assert hash_file(p) == "sha256:" + hashlib.sha256(b"whisper-lang").hexdigest()


def test_hash_file_missing_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        hash_file(tmp_path / "nope.bin")


def test_hash_tree_is_stable(tmp_path: Path):
    make_package(tmp_path, "alpha", "1.0.0", "fn main():\n    print(1)\n")
    first = hash_tree(tmp_path)
    second = hash_tree(tmp_path)
    assert first == second
    assert first.startswith("sha256:")
    assert len(first) == len("sha256:") + 64


def test_hash_tree_detects_content_change(tmp_path: Path):
    p = make_package(tmp_path, "alpha", "1.0.0", "fn main():\n    print(1)\n")
    before = hash_tree(p)
    (p / "alpha.wh").write_text("fn main():\n    print(2)\n", encoding="utf-8", newline="\n")
    assert hash_tree(p) != before


def test_hash_tree_detects_added_file(tmp_path: Path):
    p = make_package(tmp_path, "alpha", "1.0.0", "fn main():\n    print(1)\n")
    before = hash_tree(p)
    (p / "extra.wh").write_text("fn helper():\n    return 1\n", encoding="utf-8", newline="\n")
    assert hash_tree(p) != before


def test_hash_tree_ignores_bytecode_and_pycache(tmp_path: Path):
    p = make_package(tmp_path, "alpha", "1.0.0", "fn main():\n    print(1)\n")
    before = hash_tree(p)
    (p / "__pycache__").mkdir()
    (p / "__pycache__" / "alpha.wh.pyc").write_bytes(b"\x00junk")
    assert hash_tree(p) == before


def test_hash_tree_missing_dir_raises(tmp_path: Path):
    with pytest.raises(NotADirectoryError):
        hash_tree(tmp_path / "absent")


def test_hash_tree_skips_ignored_dirs(tmp_path: Path):
    p = make_package(tmp_path, "alpha", "1.0.0", "fn main():\n    print(1)\n")
    before = hash_tree(p)
    (p / ".git").mkdir()
    (p / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    assert hash_tree(p) == before


# --- build --------------------------------------------------------------------

def test_build_pins_versions_and_checksums(workspace):
    lock = workspace["lock"]
    names = [e.name for e in lock.entries]
    assert names == ["alpha", "beta"]
    assert {e.version for e in lock.entries} == {"1.2.0", "0.4.2"}
    assert all(e.checksum and e.checksum.startswith("sha256:") for e in lock.entries)
    assert lock.lock_digest == compute_lock_digest(lock.entries)


def test_build_records_source_kind_and_dependencies(workspace):
    lock = workspace["lock"]
    alpha = lock.get("alpha")
    assert alpha is not None
    assert alpha.source == "path"
    assert alpha.dependencies == {"beta": "^0.4.0"}


def test_build_is_deterministic(workspace):
    again = build(workspace["manifest"], REGISTRY, workspace["roots"])
    assert again.lock_digest == workspace["lock"].lock_digest
    assert render(again) == render(workspace["lock"])


def test_build_without_sources_leaves_checksum_empty(workspace):
    lock = build(workspace["manifest"], REGISTRY, {})
    assert lock.entries
    assert all(e.checksum is None for e in lock.entries)
    assert verify(lock) == []
    assert any("no checksum" in p for p in verify(lock, manifest=workspace["manifest"],
                                                  roots=workspace["roots"]))


def test_build_archive_source_is_checksummed(workspace, tmp_path: Path):
    archive = tmp_path / "alpha-1.2.0.zip"
    archive.write_bytes(b"PK\x03\x04 fake archive payload")
    lock = build(workspace["manifest"], REGISTRY,
                 {"alpha": archive, "beta": workspace["roots"]["beta"]})
    assert lock.get("alpha").source == "archive"
    assert lock.get("alpha").checksum == hash_file(archive)


# --- render / digest ----------------------------------------------------------

def test_render_is_sorted_and_versioned(workspace):
    text = render(workspace["lock"])
    assert f"version = {LOCKFILE_VERSION}" in text
    assert "name = \"alpha\"" in text
    assert text.index("name = \"alpha\"") < text.index("name = \"beta\"")
    assert text.startswith("# whisper.lock v2")
    assert text.endswith("\n")


def test_render_ignores_input_order(workspace):
    entries = list(workspace["lock"].entries)
    shuffled = list(reversed(entries))
    assert render(entries) == render(shuffled)


def test_render_has_no_timestamps(workspace):
    text = render(workspace["lock"])
    for marker in ("generated_at", "timestamp", "date"):
        assert marker not in text


def test_render_uses_lf_only(workspace):
    text = render(workspace["lock"])
    assert "\r" not in text


def test_render_includes_dependency_inline_table(workspace):
    text = render(workspace["lock"])
    assert 'dependencies = { beta = "^0.4.0" }' in text


def test_generator_is_recorded():
    lock = Lockfile(entries=[LockEntry("a", "1.0.0", "sha256:" + "0" * 64)],
                    generator="custom pkg 9.9").seal()
    assert 'generator = "custom pkg 9.9"' in render(lock)
    assert parse(render(lock)).generator == "custom pkg 9.9"


def test_metadata_package_count_matches(workspace):
    text = render(workspace["lock"])
    assert "package_count = 2" in text


def test_digest_changes_when_checksum_changes(workspace):
    entries = workspace["lock"].entries
    before = compute_lock_digest(entries)
    entries[0].checksum = "sha256:" + "1" * 64
    assert compute_lock_digest(entries) != before


def test_canonical_entry_is_stable():
    entry = LockEntry("a", "1.0.0", "sha256:" + "0" * 64, "registry", {"z": "^1.0.0"})
    assert canonical_entry(entry) == canonical_entry(LockEntry(
        "a", "1.0.0", "sha256:" + "0" * 64, "registry", {"z": "^1.0.0"}))


# --- parse --------------------------------------------------------------------

def test_parse_roundtrip(workspace):
    original = workspace["lock"]
    parsed = parse(render(original))
    assert [e.name for e in parsed.entries] == [e.name for e in original.entries]
    assert parsed.lock_digest == original.lock_digest
    assert parsed.version == LOCKFILE_VERSION
    assert render(parsed) == render(original)


def test_parse_preserves_source_and_dependencies(workspace):
    parsed = parse(render(workspace["lock"]))
    alpha = parsed.get("alpha")
    assert alpha.source == "path"
    assert alpha.dependencies == {"beta": "^0.4.0"}


def test_parse_rejects_v1_unversioned():
    v1 = ('[[package]]\nname = "alpha"\nversion = "1.2.0"\n')
    with pytest.raises(LockfileFormatError) as exc:
        parse(v1)
    assert "v1" in str(exc.value)


def test_parse_rejects_future_version():
    with pytest.raises(LockfileFormatError):
        parse("version = 3\n[metadata]\nlock_digest = \"sha256:x\"\n")


def test_parse_rejects_downgrade_to_v1_number():
    with pytest.raises(LockfileFormatError):
        parse("version = 1\n")


def test_parse_rejects_bad_toml():
    with pytest.raises(LockfileFormatError):
        parse("version = = 2\n")


def test_parse_rejects_missing_name():
    with pytest.raises(LockfileFormatError):
        parse('version = 2\n[[package]]\nversion = "1.0.0"\n')


def test_parse_rejects_unknown_top_level_key():
    with pytest.raises(LockfileFormatError) as exc:
        parse('version = 2\nsomeone_else = 1\n[metadata]\nlock_digest = "sha256:"\n')
    assert "someone_else" in str(exc.value)


def test_parse_rejects_non_table_dependencies():
    bad = ('version = 2\n[metadata]\nlock_digest = "sha256:x"\n'
           '[[package]]\nname = "a"\nversion = "1.0.0"\ndependencies = 3\n')
    with pytest.raises(LockfileFormatError):
        parse(bad)


def test_parse_accepts_checksum_less_entry():
    text = 'version = 2\n[metadata]\nlock_digest = "sha256:x"\n[[package]]\nname = "a"\nversion = "1.0.0"\n'
    lock = parse(text)
    assert lock.entries[0].checksum is None
    assert lock.entries[0].source == "registry"


# --- file I/O -----------------------------------------------------------------

def test_write_then_read_roundtrip(workspace):
    path = write(workspace["root"] / LOCKFILE_NAME, workspace["lock"])
    assert path.is_file()
    raw = path.read_bytes()
    assert b"\r" not in raw
    assert read(path).lock_digest == workspace["lock"].lock_digest


def test_write_creates_parent_dirs(workspace):
    nested = workspace["root"] / "deep" / "deeper" / LOCKFILE_NAME
    assert write(nested, workspace["lock"]).is_file()


def test_write_is_atomic_leaves_no_temp_files(workspace):
    target = workspace["root"] / LOCKFILE_NAME
    write(target, workspace["lock"])
    leftovers = [p.name for p in target.parent.iterdir()
                 if p.name.startswith(".whisper-lock-")]
    assert leftovers == []


def test_write_overwrites_previous_lockfile(workspace):
    target = workspace["root"] / LOCKFILE_NAME
    write(target, workspace["lock"])
    smaller = Lockfile(entries=[workspace["lock"].entries[0]]).seal()
    write(target, smaller)
    assert len(read(target).entries) == 1


def test_write_bytes_are_stable_across_rewrites(workspace):
    target = workspace["root"] / LOCKFILE_NAME
    write(target, workspace["lock"])
    first = target.read_bytes()
    write(target, read(target))
    assert target.read_bytes() == first


# --- verify -------------------------------------------------------------------

def test_verify_clean_lockfile(workspace):
    assert verify(workspace["lock"], manifest=workspace["manifest"],
                  roots=workspace["roots"]) == []


def test_verify_detects_digest_tamper(workspace):
    text = render(workspace["lock"]).replace('version = "0.4.2"', 'version = "0.4.9"')
    problems = verify(text)
    assert problems
    assert any("lock_digest mismatch" in p for p in problems)


def test_verify_detects_removed_entry_with_old_digest(workspace):
    text = render(workspace["lock"])
    beta_block = text[text.index("[[package]]", text.index('name = "alpha"')):]
    problems = verify(text.replace(beta_block, ""))
    assert problems


def test_verify_detects_reordered_entries(workspace):
    lock = workspace["lock"]
    reordered = Lockfile(entries=list(reversed(lock.entries))).seal()
    problems = verify(reordered)
    assert any("not sorted" in p for p in problems)


def test_verify_detects_duplicate_names():
    entries = [LockEntry("a", "1.0.0", "sha256:" + "0" * 64),
               LockEntry("a", "2.0.0", "sha256:" + "1" * 64)]
    problems = verify(Lockfile(entries=entries).seal())
    assert any("duplicate" in p for p in problems)


def test_verify_rejects_non_sha256_checksum():
    lock = Lockfile(entries=[LockEntry("a", "1.0.0", "md5:abc")]).seal()
    assert any("not sha256" in p for p in verify(lock))


def test_verify_rejects_unknown_source():
    lock = Lockfile(entries=[LockEntry("a", "1.0.0", "sha256:" + "0" * 64,
                                       source="sneakernet")]).seal()
    assert any("unknown source" in p for p in verify(lock))


def test_verify_flags_missing_digest():
    lock = Lockfile(entries=[LockEntry("a", "1.0.0", "sha256:" + "0" * 64)])
    assert any("lock_digest" in p for p in verify(lock))


def test_verify_detects_mutated_source_content(workspace):
    beta = workspace["roots"]["beta"]
    (beta / "beta.wh").write_text("fn main():\n    print(666)\n",
                                  encoding="utf-8", newline="\n")
    problems = verify(workspace["lock"], manifest=workspace["manifest"],
                      roots=workspace["roots"])
    assert any("beta checksum mismatch" in p for p in problems)


def test_verify_detects_missing_source_dir(workspace):
    import shutil
    shutil.rmtree(workspace["roots"]["alpha"])
    problems = verify(workspace["lock"], manifest=workspace["manifest"],
                      roots=workspace["roots"])
    assert any("cannot read source" in p for p in problems)


def test_verify_detects_manifest_drift(workspace):
    stricter = make_manifest({"alpha": "^2.0.0", "beta": "~0.4.0"})
    problems = verify(workspace["lock"], manifest=stricter)
    assert any("does not satisfy spec" in p for p in problems)


def test_verify_detects_missing_locked_package(workspace):
    widened = make_manifest({"alpha": "^1.0.0", "beta": "~0.4.0", "gamma": "^1.0.0"})
    problems = verify(workspace["lock"], manifest=widened)
    assert any("missing locked package 'gamma'" in p for p in problems)


def test_verify_detects_unlocked_transitive_dep(workspace):
    lock = workspace["lock"]
    lock.entries.append(LockEntry("orphan", "1.0.0", "sha256:" + "0" * 64,
                                  dependencies={"ghost": "^1.0.0"}))
    lock.seal()
    problems = verify(lock, manifest=workspace["manifest"])
    assert any("unlocked 'ghost'" in p for p in problems)


def test_verify_reports_format_error_as_problem():
    assert verify("version = 1\n")


def test_verify_or_raise_passes_clean_lock(workspace):
    assert verify_or_raise(render(workspace["lock"]),
                           manifest=workspace["manifest"],
                           roots=workspace["roots"]).lock_digest


def test_verify_or_raise_raises_integrity_error(workspace):
    text = render(workspace["lock"]).replace('version = "1.2.0"', 'version = "9.9.9"')
    with pytest.raises(IntegrityError) as exc:
        verify_or_raise(text)
    assert exc.value.problems


# --- diff ---------------------------------------------------------------------

def test_diff_reports_version_change(workspace):
    old = workspace["lock"]
    new = Lockfile(entries=[LockEntry(e.name, e.version, e.checksum, e.source,
                                      dict(e.dependencies)) for e in old.entries])
    new.get("beta").version = "0.5.0"
    delta = diff(old, new)
    assert delta["changed"]["beta"]["version"] == ("0.4.2", "0.5.0")
    assert delta["added"] == [] and delta["removed"] == []


def test_diff_reports_added_and_removed(workspace):
    old = workspace["lock"]
    new = Lockfile(entries=[LockEntry("zeta", "1.0.0", "sha256:" + "2" * 64)])
    delta = diff(old, new)
    assert delta["added"] == ["zeta"]
    assert delta["removed"] == ["alpha", "beta"]


def test_diff_reports_checksum_change(workspace):
    old = workspace["lock"]
    new = parse(render(old))
    new.get("alpha").checksum = "sha256:" + "3" * 64
    delta = diff(old, new)
    assert "checksum" in delta["changed"]["alpha"]


def test_diff_identical_lockfiles_is_empty(workspace):
    same = parse(render(workspace["lock"]))
    assert diff(workspace["lock"], same) == {"added": [], "removed": [], "changed": {}}


# --- CLI / packaging ----------------------------------------------------------

def test_module_has_pass_token():
    assert PASS_TOKEN == "WHISP-662 PASS"


def test_cli_self_check_exits_zero():
    proc = subprocess.run([sys.executable, str(MODULE_PATH)], capture_output=True,
                          text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr
    assert PASS_TOKEN in proc.stdout
    assert "reproducible rewrite identical: True" in proc.stdout
    assert "content mutation detected: True" in proc.stdout


def test_cli_detects_all_integrity_probes():
    proc = subprocess.run([sys.executable, str(MODULE_PATH)], capture_output=True,
                          text=True, timeout=180)
    out = proc.stdout
    assert "clean verify problems: []" in out
    assert "digest tamper detected: True" in out


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
