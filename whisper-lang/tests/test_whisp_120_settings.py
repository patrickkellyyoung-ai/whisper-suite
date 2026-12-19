import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ide" / "js" / "settings.js"


def node(filename, action, value=None):
    args = ["node", str(SCRIPT), "--file", str(filename), action]
    if value is not None:
        args.append(json.dumps(value))
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", timeout=20)


def read_result(result):
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_settings_survive_separate_node_processes_and_partial_updates(tmp_path):
    filename = tmp_path / "settings.json"
    assert read_result(node(filename, "load"))["toolchainPath"] == "whisper"
    executable = r"C:\Program Files\Whisper\whisper.exe"
    read_result(node(filename, "save", {"toolchainPath": executable, "fontSize": 18, "wordWrap": True}))
    reopened = read_result(node(filename, "load"))
    assert reopened["toolchainPath"] == executable
    assert reopened["fontSize"] == 18 and reopened["wordWrap"] is True
    read_result(node(filename, "save", {"theme": "light"}))
    changed = read_result(node(filename, "load"))
    assert changed["theme"] == "light" and changed["toolchainPath"] == executable
    assert changed["fontSize"] == 18
    assert not list(tmp_path.glob("settings.json.tmp-*"))
    print("real disk settings persist across Node restarts with external toolchain path")


def test_configured_external_executable_runs_the_same_standalone_whisper_cli(tmp_path):
    filename = tmp_path / "settings.json"
    read_result(node(filename, "save", {"toolchainPath": sys.executable}))
    argv = read_result(node(filename, "argv", ["-m", "whisper_lang.cli.main", "--version"]))
    assert argv[0] == sys.executable
    result = subprocess.run(argv, cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(ROOT)},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "whisper 0.1.0"
    literal = ["run", "a b.wh", "; not shell syntax", "--", ""]
    assert read_result(node(filename, "argv", literal)) == [sys.executable, *literal]


def test_invalid_values_do_not_overwrite_existing_persistent_settings(tmp_path):
    filename = tmp_path / "settings.json"
    read_result(node(filename, "save", {"fontSize": 20}))
    original = filename.read_bytes()
    for value in ({"fontSize": 7}, {"tabSize": 1.5}, {"theme": "unknown"}, {"wordWrap": "yes"},
                  {"toolchainPath": ""}, {"toolchainPath": "tool\ninjected"}, {"private_secret": "rejected"}):
        result = node(filename, "save", value)
        assert result.returncode != 0 and result.stdout == ""
        assert filename.read_bytes() == original
    assert read_result(node(filename, "load"))["fontSize"] == 20


def test_corrupted_schemas_and_storage_errors_surface_without_silent_defaults(tmp_path):
    filename = tmp_path / "settings.json"
    filename.write_text("invalid JSON", encoding="utf-8")
    result = node(filename, "load")
    assert result.returncode != 0 and result.stdout == ""
    filename.write_text(json.dumps({"whisper.ide.settings.v1": json.dumps({"version": 99, "settings": {}})}),
                        encoding="utf-8")
    unsupported = node(filename, "load")
    assert unsupported.returncode != 0 and "schema" in unsupported.stderr
    directory_error = node(tmp_path, "save", {"theme": "dark"})
    assert directory_error.returncode != 0 and directory_error.stderr
    reset = read_result(node(filename, "reset"))
    assert reset["fontSize"] == 14 and reset["toolchainPath"] == "whisper"
    assert read_result(node(filename, "load")) == reset


def main():
    code = pytest.main([__file__, "-q", "-s"])
    if code == 0:
        print("WHISP-120 PASS: persistent settings, validated writes and real external CLI invocation")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
