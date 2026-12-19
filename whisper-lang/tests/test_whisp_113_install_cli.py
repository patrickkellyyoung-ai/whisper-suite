import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.install_whisper_cli import _path_with, install
from whisper_lang import __version__


def command(installed, arguments, cwd):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PATH"] = str(installed.bin_dir) + os.pathsep + env.get("PATH", "")
    shell = subprocess.list2cmdline([os.environ.get("COMSPEC", "cmd.exe")])
    invocation = subprocess.list2cmdline(["whisper", *arguments])
    return subprocess.run(
        f'{shell} /d /s /c "{invocation}"',
        cwd=cwd, env=env, capture_output=True, text=True, timeout=20,
    )


def test_discovered_launcher_runs_real_version_outside_repository_without_ide(tmp_path):
    installed = install(tmp_path / "custom bin %tag% & tools!")
    outside = tmp_path / "outside"
    outside.mkdir()
    result = command(installed, ["--version"], outside)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"whisper {__version__}"
    assert installed.launcher.is_file() and installed.bootstrap.is_file()


def test_arguments_paths_with_spaces_and_real_guest_program_are_forwarded(tmp_path):
    installed = install(tmp_path / "bin")
    outside = tmp_path / "outside"
    outside.mkdir()
    program = outside / "my program & output.wh"
    program.write_text("let answer = 40 + 2\nprint(answer)\n", encoding="utf-8")
    result = command(installed, ["run", program.name], outside)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["42"]
    help_result = command(installed, ["--help"], outside)
    assert help_result.returncode == 0 and "build" in help_result.stdout


def test_real_cli_nonzero_exit_is_not_hidden_by_batch_launcher(tmp_path):
    installed = install(tmp_path / "bin")
    result = command(installed, ["check", "missing.wh"], tmp_path)
    assert result.returncode != 0
    assert "no such file" in result.stderr


def test_reinstall_is_idempotent_and_refuses_locally_edited_launcher(tmp_path):
    directory = tmp_path / "bin"
    installed = install(directory)
    before = {path.name: (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
              for path in directory.iterdir()}
    assert install(directory) == installed
    after = {path.name: (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
             for path in directory.iterdir()}
    assert before == after
    installed.bootstrap.write_text("# user's custom launcher\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="edited"):
        install(directory)
    assert installed.bootstrap.read_text(encoding="utf-8") == "# user's custom launcher\n"


def test_unowned_command_and_invalid_source_do_not_get_overwritten(tmp_path):
    directory = tmp_path / "bin"
    directory.mkdir()
    launcher = directory / "whisper.cmd"
    launcher.write_text("@echo my existing command\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="unowned"):
        install(directory)
    assert launcher.read_text(encoding="utf-8") == "@echo my existing command\n"
    with pytest.raises(FileNotFoundError):
        install(tmp_path / "invalid", source_root=tmp_path)
    assert not (tmp_path / "invalid").exists()


def test_user_path_append_preserves_existing_entries_and_deduplicates(tmp_path):
    directory = (tmp_path / "bin").resolve()
    original = r"C:\Existing;C:\Other"
    updated, changed = _path_with(original, directory)
    assert changed and updated.startswith(original + ";")
    same, changed = _path_with(updated, Path(str(directory).upper()))
    assert not changed and same == updated


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_113_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
