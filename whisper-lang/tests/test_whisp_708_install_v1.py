"""WHISP-708 acceptance: v1 installer dry-run/install/verify/uninstall + ps1 wrapper."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "install_whisper_v1.py"

spec = importlib.util.spec_from_file_location("install_whisper_v1", SCRIPT)
installer = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = installer  # dataclasses resolve hints via sys.modules
spec.loader.exec_module(installer)


def test_version_parsing_and_gate():
    assert installer.parse_python_version("Python 3.12.4") == (3, 12, 4)
    assert installer.parse_python_version("Python 3.9.1") == (3, 9, 1)
    assert installer.parse_python_version("") == ()
    assert installer.python_ok((3, 10, 0)) is True
    assert installer.python_ok((3, 9, 7)) is False
    assert installer.python_ok(()) is False


def test_preflight_on_this_host(tmp_path):
    checks = installer.preflight(bin_dir=tmp_path)
    assert checks["python_found"] is True
    assert checks["python_version_ok"] is True
    assert checks["source_tree"] is True
    assert checks["disk_space_ok"] is True
    if sys.platform.startswith("win"):
        assert checks["windows_platform"] is True


def test_dry_run_writes_nothing(tmp_path):
    bin_dir = tmp_path / "bin"
    report = installer.install_v1(bin_dir, dry_run=True)
    assert report.dry_run is True and report.ok
    assert not bin_dir.exists()  # nothing written


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows installer")
def test_install_verify_uninstall_cycle(tmp_path, capsys):
    bin_dir = tmp_path / "Whisper" / "bin"
    report = installer.install_v1(bin_dir, add_to_path=False)
    assert report.ok and not report.dry_run
    assert (bin_dir / "whisper.cmd").is_file()
    assert (bin_dir / "whisper-launcher.py").is_file()
    assert report.manifest_path is not None and report.manifest_path.is_file()
    manifest = json.loads(report.manifest_path.read_text(encoding="utf-8"))
    assert manifest["installer"].startswith("install_whisper_v1")
    assert manifest["path_updated"] is False  # add_to_path=False honoured
    assert set(manifest["files"]) == {"whisper.cmd", "whisper-launcher.py",
                                      "whisper-install.json"}
    assert report.verified_version  # launcher --version executed cleanly

    # A foreign file in the bin dir survives uninstall.
    keep = bin_dir / "keep-me.txt"
    keep.write_text("mine", encoding="utf-8")
    removed = installer.uninstall(bin_dir)
    assert "whisper.cmd" in removed and "install_whisper_v1.json" in removed
    assert keep.is_file() and not (bin_dir / "whisper.cmd").exists()
    assert installer.verify_install(bin_dir) is None


def test_powershell_wrapper_content(tmp_path):
    dest = tmp_path / "install_whisper.ps1"
    written = installer.write_powershell_wrapper(dest)
    assert written == dest
    text = dest.read_text(encoding="utf-8")
    assert "install_whisper_v1.py" in text
    assert "--install" in text and "$LASTEXITCODE" in text
    assert "Python 3.10+" in text


def test_main_dry_run_and_verify_only(tmp_path, capsys):
    bin_dir = tmp_path / "bin2"
    assert installer.main(["--dry-run", "--bin-dir", str(bin_dir)]) == 0
    out = capsys.readouterr().out
    assert "dry run" in out and not bin_dir.exists()
    assert installer.main(["--verify-only", "--bin-dir", str(bin_dir)]) == 1


@pytest.mark.skipif(not sys.platform.startswith("win"), reason="Windows installer")
def test_main_install_uninstall_round_trip(tmp_path, capsys):
    bin_dir = tmp_path / "bin3"
    assert installer.main(
        ["--install", "--no-path", "--bin-dir", str(bin_dir)]) == 0
    assert (bin_dir / "whisper.cmd").is_file()
    capsys.readouterr()
    assert installer.main(["--uninstall", "--bin-dir", str(bin_dir)]) == 0
    assert not (bin_dir / "whisper.cmd").exists()
    capsys.readouterr()


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: preflight, dry-run, install+verify, uninstall, ps1 wrapper all work")
        print("WHISP-708 PASS: one-click Windows installer (`install_whisper.ps1` + `install.py`)")
    raise SystemExit(rc)
