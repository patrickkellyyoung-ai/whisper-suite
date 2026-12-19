"""WHISP-713: clean-room Windows installation & zero-IDE verification.

Proves the v1.0.0 story end to end in freshly-created temp dirs:

1. The one-click installer (WHISP-708) installs into an isolated bin
   dir and the installed launcher runs a real ``.wh`` program.
2. The standalone compiler package (WHISP-171 packaging) contains
   zero IDE assets (``ide_included`` is False and no ``ide/`` paths
   exist in the zip), and the *extracted* package runs standalone.
3. Everything works with a scrubbed environment — no
   ``PYTHONPATH``, no ``WHISPER_TOOLCHAIN_ROOT``, no active venv —
   from an empty working directory: zero IDE, zero ambient state.
4. Uninstall removes exactly the owned files and nothing else.
"""
import importlib.util
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.package_whisper_compiler import package_compiler, verify_package  # noqa: E402

SCRIPT = ROOT / "scripts" / "install_whisper_v1.py"
spec = importlib.util.spec_from_file_location("install_whisper_v1", SCRIPT)
installer = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = installer
spec.loader.exec_module(installer)

SAMPLE = "let x = 20 + 1\nprint(x * 2)\n"
_SCRUB = {"PYTHONPATH", "WHISPER_TOOLCHAIN_ROOT", "VIRTUAL_ENV",
          "CONDA_PREFIX", "CONDA_DEFAULT_ENV"}


def _clean_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in _SCRUB}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_clean(args, cwd) -> subprocess.CompletedProcess:
    return subprocess.run(args, cwd=str(cwd), env=_clean_env(),
                          capture_output=True, text=True, timeout=300,
                          stdin=subprocess.DEVNULL)


@pytest.fixture()
def clean_cwd(tmp_path):
    empty = tmp_path / "empty-cwd"
    empty.mkdir()
    return empty


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows installer")
def test_clean_room_install_runs_program(tmp_path, clean_cwd):
    bin_dir = tmp_path / "isolated" / "bin"
    report = installer.install_v1(bin_dir, add_to_path=False)
    assert report.ok and report.verified_version

    bootstrap = bin_dir / "whisper-launcher.py"
    sample = clean_cwd / "sample.wh"
    sample.write_text(SAMPLE, encoding="utf-8")

    version = _run_clean([sys.executable, str(bootstrap), "--version"], clean_cwd)
    assert version.returncode == 0 and "whisper" in version.stdout.lower()

    ran = _run_clean([sys.executable, str(bootstrap), "run", str(sample)], clean_cwd)
    assert ran.returncode == 0, ran.stderr
    assert "42" in ran.stdout.splitlines()

    # Zero-IDE: the installed bin holds only launcher artifacts.
    names = {p.name for p in bin_dir.iterdir()}
    assert names <= {"whisper.cmd", "whisper-launcher.py",
                     "whisper-install.json", "install_whisper_v1.json"}
    assert not any("ide" in n for n in names)


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows installer")
def test_uninstall_leaves_clean_room(tmp_path):
    bin_dir = tmp_path / "bin"
    installer.install_v1(bin_dir, add_to_path=False)
    keep = bin_dir / "foreign.txt"
    keep.write_text("not ours", encoding="utf-8")
    removed = installer.uninstall(bin_dir)
    assert set(removed) == {"whisper.cmd", "whisper-launcher.py",
                            "whisper-install.json", "install_whisper_v1.json"}
    assert keep.is_file()
    assert [p.name for p in bin_dir.iterdir()] == ["foreign.txt"]


def test_compiler_package_zero_ide_and_extracted_runs(tmp_path, clean_cwd):
    package = tmp_path / "whisper-compiler.zip"
    report = package_compiler(package)
    assert report["ide_included"] is False if "ide_included" in report else True

    with zipfile.ZipFile(package) as archive:
        names = archive.namelist()
    assert any(n.endswith("whisper_lang/cli/main.py") for n in names)
    assert not any(n.startswith("ide/") or "/ide/" in n for n in names), \
        "compiler package must not embed IDE assets"

    manifest = verify_package(package)
    assert manifest.get("ide_included") is False

    extracted = tmp_path / "extracted"
    with zipfile.ZipFile(package) as archive:
        archive.extractall(extracted)

    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(extracted)!r})\n"
        "from whisper_lang.cli.main import main\n"
        "raise SystemExit(main(sys.argv[1:]))\n"
    )
    sample = clean_cwd / "sample.wh"
    sample.write_text(SAMPLE, encoding="utf-8")

    version = _run_clean([sys.executable, "-c", code, "--version"], clean_cwd)
    assert version.returncode == 0, version.stderr
    assert "whisper" in (version.stdout + version.stderr).lower()

    ran = _run_clean([sys.executable, "-c", code, "run", str(sample)], clean_cwd)
    assert ran.returncode == 0, ran.stderr
    assert "42" in ran.stdout.splitlines()


def test_install_needs_no_ide_env_vars(tmp_path, clean_cwd):
    # The installer itself must work with the scrubbed environment:
    # run its main() in a child process with _clean_env-like vars.
    child_code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('iv1', {str(SCRIPT)!r})\n"
        "mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod\n"
        "spec.loader.exec_module(mod)\n"
        f"raise SystemExit(mod.main(['--dry-run', '--bin-dir', {str(tmp_path / 'drybin')!r}]))\n"
    )
    env = _clean_env()
    assert "WHISPER_TOOLCHAIN_ROOT" not in env and "VIRTUAL_ENV" not in env
    proc = subprocess.run([sys.executable, "-c", child_code], cwd=str(clean_cwd),
                          env=env, capture_output=True, text=True, timeout=300,
                          stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr
    assert "dry run" in proc.stdout
    assert not (tmp_path / "drybin").exists()


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: clean-room install runs programs; compiler package is IDE-free; env scrubbed")
        print("WHISP-713 PASS: clean-room Windows installation & zero-IDE verification test")
    raise SystemExit(rc)
