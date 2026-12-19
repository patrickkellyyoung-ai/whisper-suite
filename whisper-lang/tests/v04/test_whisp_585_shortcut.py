"""Native COM shortcut metadata and actual saved-command execution on Windows."""
import subprocess
import sys
from pathlib import Path

import pytest

from whisper_lang.tools.win_shortcut import ShortcutError, create_shortcut, create_whisper_shortcut, read_shortcut


def _execute_saved_command(info):
    command = subprocess.list2cmdline([info.target]) + " " + info.arguments
    return subprocess.run(command, executable=info.target, cwd=info.working_directory,
                          capture_output=True, text=True, encoding="utf-8", timeout=15,
                          creationflags=subprocess.CREATE_NO_WINDOW)


def test_native_lnk_metadata_preserves_quoted_unicode_arguments_and_real_execution(tmp_path):
    directory = tmp_path / "app space \u03bb"
    directory.mkdir()
    script = directory / "actual program.py"
    script.write_text('import sys,json;print(json.dumps(sys.argv[1:]))', encoding="utf-8")
    arguments = [str(script), "space value", 'quote " value', "trailing\\"]
    path = directory / "Run App.lnk"
    info = create_shortcut(sys.executable, path, args=arguments, working_directory=directory,
                           description='literal " ; $HOME \u03bb', window_style=7)
    assert Path(info.target) == Path(sys.executable)
    assert Path(info.path) == path and Path(info.working_directory) == directory
    assert info.description == 'literal " ; $HOME \u03bb' and info.window_style == 7
    assert info.arguments == subprocess.list2cmdline(arguments)
    result = _execute_saved_command(read_shortcut(path))
    assert result.returncode == 0, result.stderr
    import json
    assert json.loads(result.stdout) == arguments[1:]


def test_real_whisper_app_saved_command_runs_from_app_directory(tmp_path):
    directory = tmp_path / "Whisper App"
    directory.mkdir()
    script = directory / "app.wh"
    script.write_text('fn main():\n    import fs\n    fs.write_text("marker.txt", "WHISP_SHORTCUT_EXECUTED")\n    return 0\n',
                      encoding="utf-8")
    info = create_whisper_shortcut(script, directory / "Whisper App.lnk")
    result = _execute_saved_command(info)
    assert result.returncode == 0, result.stderr
    assert (directory / "marker.txt").read_text() == "WHISP_SHORTCUT_EXECUTED"


def test_existing_shortcut_preserved_until_explicit_overwrite(tmp_path):
    path = tmp_path / "Existing.lnk"
    create_shortcut(sys.executable, path, args=["-c", 'print("first")'])
    before = path.read_bytes()
    with pytest.raises(ShortcutError) as caught:
        create_shortcut(sys.executable, path, args=["-c", 'print("second")'])
    assert caught.value.code == "FILE_EXISTS" and path.read_bytes() == before
    info = create_shortcut(sys.executable, path, args=["-c", 'print("second")'], overwrite=True)
    result = _execute_saved_command(info)
    assert result.returncode == 0 and result.stdout.strip() == "second"
    assert {item.name for item in tmp_path.iterdir()} == {"Existing.lnk"}


def test_invalid_inputs_never_create_shortcuts(tmp_path):
    path = tmp_path / "Invalid.lnk"
    for options in ({"args": "string"}, {"window_style": True}, {"overwrite": "yes"},
                    {"working_directory": tmp_path / "absent"}, {"args": ["nul\0value"]}):
        with pytest.raises(ShortcutError):
            create_shortcut(sys.executable, path, **options)
        assert not path.exists()
    with pytest.raises(ShortcutError):
        create_whisper_shortcut(tmp_path / "absent.wh", path)
    with pytest.raises(ShortcutError):
        create_shortcut(sys.executable, tmp_path / "wrong.txt")
    with pytest.raises(ShortcutError):
        read_shortcut(path)


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_585_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
