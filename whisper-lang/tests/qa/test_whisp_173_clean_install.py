"""Clean-room source installation: real packaged CLI, toolchain and runtime, no IDE."""
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.package_whisper_compiler import package_compiler, verify_package


@pytest.fixture()
def clean_install(tmp_path):
    archive = tmp_path / "standalone.zip"
    package_compiler(archive)
    verify_package(archive)
    source = tmp_path / "installed compiler source"
    with zipfile.ZipFile(archive) as package:
        package.extractall(source)
    bin_dir = tmp_path / "user bin"
    env = dict(os.environ)
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(key, None)
    shell = Path(os.environ.get("COMSPEC", r"C:\Windows\System32\cmd.exe"))
    env["PATH"] = str(bin_dir) + os.pathsep + str(shell.parent)
    install = subprocess.run(
        [sys.executable, "-I", str(source / "scripts" / "install_whisper_cli.py"),
         "--install", "--bin-dir", str(bin_dir), "--no-path"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
    )
    assert install.returncode == 0, install.stderr
    assert not (source / "ide").exists()

    def whisper(*arguments, cwd=tmp_path):
        invocation = subprocess.list2cmdline(["whisper", *map(str, arguments)])
        command = subprocess.list2cmdline([str(shell)]) + f' /d /s /c "{invocation}"'
        return subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=30)

    return source, tmp_path, env, whisper


def test_clean_installed_cli_runs_real_new_fmt_check_lint_test_build_and_run(clean_install):
    source, outside, env, whisper = clean_install
    created = whisper("new", "cleanroom")
    assert created.returncode == 0, created.stderr
    project = outside / "cleanroom"
    main = project / "src" / "main.wh"
    main.write_text("let total = 6 * 7   \nprint(total)\n", encoding="utf-8")
    test = project / "tests" / "test_main.wh"
    test.write_text("let total = 6 * 7\nassert total == 42\n", encoding="utf-8")
    for args in (
        ("fmt", main), ("fmt", "--check", main), ("check", main), ("lint", main),
        ("pkg", "validate", project), ("test", project / "tests"),
    ):
        result = whisper(*args, cwd=project)
        assert result.returncode == 0, f"{args}: {result.stdout}\n{result.stderr}"
    interpreted = whisper("run", main, cwd=project)
    assert interpreted.returncode == 0 and interpreted.stdout.splitlines() == ["42"]
    built = outside / "standalone_program.py"
    result = whisper("build", main, "-o", built, cwd=project)
    assert result.returncode == 0 and built.is_file(), result.stderr
    standalone = subprocess.run(
        [sys.executable, "-I", str(built)], cwd=outside, env=env,
        capture_output=True, text=True, timeout=30,
    )
    assert standalone.returncode == 0 and standalone.stdout == interpreted.stdout
    bootstrap = (outside / "user bin" / "whisper-launcher.py").read_text(encoding="utf-8")
    assert repr(str(source.resolve())) in bootstrap


def test_clean_installed_test_runner_rejects_real_failed_guest_assertion(clean_install):
    _, outside, _, whisper = clean_install
    test = outside / "wrong_total.wh"
    test.write_text("let total = 6 * 7\nassert total == 41\n", encoding="utf-8")
    result = whisper("test", test)
    assert result.returncode != 0
    assert "FAIL" in result.stdout and "PASS" not in result.stdout
    missing = whisper("run", "missing.wh")
    assert missing.returncode != 0 and "no such file" in missing.stderr


def test_extracted_native_buffer_and_arc_runtime_load_from_package_under_isolated_python(clean_install):
    source, outside, env, _ = clean_install
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "root = Path(sys.argv[1]).resolve()\n"
        "sys.path.insert(0, str(root))\n"
        "import whisper_lang.runtime.buffers as buffers\n"
        "from whisper_lang.runtime.memory import MemoryTracker\n"
        "if not Path(buffers.__file__).resolve().is_relative_to(root):\n"
        "    raise RuntimeError('runtime loaded from outside installed package')\n"
        "tracker = MemoryTracker()\n"
        "with tracker.scope('installed-runtime') as region:\n"
        "    buffer = buffers.ByteBuffer(16)\n"
        "    region.allocate(buffer, size=16)\n"
        "    layout = buffers.StructLayout([('value', 'Q'), ('tag', 'I')])\n"
        "    layout.pack_into(buffer, 0, {'value': 42, 'tag': 7})\n"
        "    if layout.unpack_from(buffer) != {'value': 42, 'tag': 7}:\n"
        "        raise RuntimeError('installed binary layout corrupted')\n"
        "tracker.assert_no_leaks()\n"
        "if tracker.stats.allocated != 1 or tracker.stats.freed != 1:\n"
        "    raise RuntimeError('installed ARC accounting failed')\n"
        "print('CLEAN_INSTALLED_RUNTIME_OK')\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(source)], cwd=outside, env=env,
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "CLEAN_INSTALLED_RUNTIME_OK"


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_173_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
