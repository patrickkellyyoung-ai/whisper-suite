"""Assemble a Windows v1 build bundle with its own CPython, CLI and stdlib, not an IDE."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.package_whisper_compiler import MANIFEST, _snapshot, verify_package

VERSION = "1.0.0"
_LAUNCHER = r"""
using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;

public static class WhisperLauncher {
    static string Quote(string value) {
        StringBuilder result = new StringBuilder("\"");
        int slashes = 0;
        foreach (char ch in value) {
            if (ch == '\\') { slashes++; continue; }
            if (ch == '"') result.Append('\\', slashes * 2 + 1);
            else result.Append('\\', slashes);
            result.Append(ch);
            slashes = 0;
        }
        result.Append('\\', slashes * 2);
        return result.Append('"').ToString();
    }
    public static int Main(string[] args) {
        string root = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location);
        StringBuilder arguments = new StringBuilder(Quote(Path.Combine(root, "whisper-launcher.py")));
        foreach (string argument in args) arguments.Append(" ").Append(Quote(argument));
        ProcessStartInfo start = new ProcessStartInfo(Path.Combine(root, "runtime", "python.exe"));
        start.Arguments = arguments.ToString();
        start.UseShellExecute = false;
        try {
            using (Process child = Process.Start(start)) {
                if (child == null) { Console.Error.WriteLine("whisper: interpreter did not start"); return 127; }
                child.WaitForExit();
                return child.ExitCode;
            }
        } catch (System.ComponentModel.Win32Exception error) {
            Console.Error.WriteLine("whisper: interpreter launch failed: " + error.Message);
            return 127;
        }
    }
}
"""
_COMPILE = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$config = [Console]::In.ReadToEnd() | ConvertFrom-Json
Add-Type -TypeDefinition $config.source -OutputAssembly $config.output -OutputType ConsoleApplication
[Console]::Out.Write('LAUNCHER_BUILD_OK')
"""


class PackageError(RuntimeError):
    pass


def _zip_member(archive: zipfile.ZipFile, name: str, data: bytes) -> None:
    info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o644 << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    archive.writestr(info, data, compresslevel=6)


def _stdlib_zip(home: Path) -> bytes:
    library = home / "Lib"
    excluded = {"site-packages", "__pycache__", "test", "idlelib", "turtledemo", "ensurepip"}
    contents = {}
    for parent, directories, files in os.walk(library):
        directories[:] = sorted(directory for directory in directories if directory not in excluded)
        for name in sorted(files):
            path = Path(parent) / name
            if path.suffix.lower() in (".pyc", ".pyo"):
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(library):
                raise PackageError(f"runtime library cannot link outside its tree: {path}")
            contents[path.relative_to(library).as_posix()] = path.read_bytes()
    if "encodings/__init__.py" not in contents or "json/__init__.py" not in contents:
        raise PackageError("runtime lacks essential Python standard library packages")
    with io.BytesIO() as buffer:
        with zipfile.ZipFile(buffer, "w") as archive:
            for name, data in sorted(contents.items()):
                _zip_member(archive, name, data)
        return buffer.getvalue()


def _runtime_snapshot(home: Path) -> dict[str, bytes]:
    tag = f"python{sys.version_info.major}{sys.version_info.minor}"
    required = ["python.exe", tag + ".dll", "LICENSE.txt"]
    for name in required:
        if not (home / name).is_file():
            raise PackageError(f"required CPython runtime file missing: {home / name}")
    if not (home / "DLLs").is_dir() or not (home / "Lib").is_dir():
        raise PackageError("CPython DLLs and Lib directories are required")
    contents = {}
    names = required + [name for name in ("python3.dll", "vcruntime140.dll", "vcruntime140_1.dll")
                        if (home / name).is_file()]
    for name in names:
        path = home / name
        if path.is_symlink() or not path.resolve().is_relative_to(home):
            raise PackageError(f"runtime cannot link outside its tree: {path}")
        contents[f"runtime/{name}"] = path.read_bytes()
    executable = contents["runtime/python.exe"]
    offset = struct.unpack_from("<I", executable, 0x3C)[0] if len(executable) >= 64 else 0
    if (offset < 64 or offset + 6 > len(executable) or executable[offset:offset + 4] != b"PE\0\0"
            or struct.unpack_from("<H", executable, offset + 4)[0] != 0x8664):
        raise PackageError("runtime python.exe must be a Windows x64 PE executable")
    for directory in ("DLLs", "tcl"):
        if not (home / directory).exists():
            continue
        for path in sorted((home / directory).rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(home):
                raise PackageError(f"runtime cannot link outside its tree: {path}")
            contents["runtime/" + path.relative_to(home).as_posix()] = path.read_bytes()
    contents[f"runtime/{tag}.zip"] = _stdlib_zip(home)
    contents[f"runtime/{tag}._pth"] = (tag + ".zip\nDLLs\n..\n").encode("ascii")
    return contents


def _compile_launcher() -> bytes:
    executable = shutil.which("powershell.exe")
    if executable is None:
        raise PackageError("Windows PowerShell is required to compile the console launcher")
    with tempfile.TemporaryDirectory(prefix="whisper-launcher-build-") as temporary:
        output = Path(temporary) / "whisper.exe"
        result = subprocess.run([executable, "-NoProfile", "-NonInteractive", "-Command", _COMPILE],
                                input=json.dumps({"source": _LAUNCHER, "output": str(output)}),
                                capture_output=True, text=True, encoding="utf-8", timeout=60)
        if result.returncode or "LAUNCHER_BUILD_OK" not in result.stdout:
            raise PackageError(result.stderr.strip() or result.stdout.strip())
        return output.read_bytes()


def _smoke_bundle(archive: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="whisper-bundle-smoke-") as temporary:
        directory = Path(temporary)
        with zipfile.ZipFile(archive) as package:
            package.extractall(directory)
        environment = dict(os.environ, PATH="", PYTHONHOME=r"C:\unavailable\python",
                           PYTHONPATH=r"C:\unavailable\modules")
        source = directory / "bundle-check.wh"
        source.write_text("fn main():\n    print(6 * 7)\n    return 0\n", encoding="utf-8")
        commands = [
            [str(directory / "runtime" / "python.exe"), "-c",
             "import sys,json,sqlite3,ssl,struct;"
             "print(json.dumps([sys.flags.isolated,sys.flags.ignore_environment,struct.calcsize('P'),sys.version_info[:2]]))"],
            [str(directory / "whisper.exe"), "--version"],
            [str(directory / "whisper.exe"), "run", str(source)],
        ]
        outputs = []
        for command in commands:
            result = subprocess.run(command, cwd=directory, env=environment,
                                    capture_output=True, text=True, timeout=15)
            if result.returncode:
                raise PackageError("bundled runtime self-test failed: " + result.stderr)
            outputs.append(result.stdout.strip())
        if (json.loads(outputs[0]) != [1, 1, 8, list(sys.version_info[:2])]
                or outputs[1] != "whisper " + VERSION or outputs[2] != "42"):
            raise PackageError("bundled interpreter/launcher self-test outputs did not match: " + repr(outputs))
        return {"python_isolated": json.loads(outputs[0])[0],
                "version_output": outputs[1], "whisper_run_output": outputs[2]}


def package_compiler(output: Path | str, *, source_root: Path | str = ROOT,
                     python_home: Path | str = sys.base_prefix) -> dict:
    """Bundle the current source snapshot and the builder's matching Windows CPython.

    Version stamping changes only the copied package's build label. This is not
    release qualification. Windows .NET Framework runs the real console launcher;
    Python is bundled with its license and isolated _pth, excluding site-packages.
    Optional Rust/Node toolchains and third-party AI/Python bridges are not bundled.
    """
    if os.name != "nt" or sys.implementation.name != "cpython" or struct.calcsize("P") != 8:
        raise PackageError("builder requires 64-bit Windows CPython")
    output = Path(output).resolve()
    if output.suffix.lower() != ".zip":
        raise PackageError("output must be a .zip archive")
    source = Path(source_root).resolve(strict=True)
    home = Path(python_home).resolve(strict=True)
    contents = _snapshot(source)
    initial = contents["whisper_lang/__init__.py"].decode("utf-8")
    version = re.search(r"(?m)^__version__\s*=\s*(['\"])([^'\"]+)\1\s*$", initial)
    if version is None:
        raise PackageError("source package version declaration cannot be stamped safely")
    contents["whisper_lang/__init__.py"] = (
        initial[:version.start()] + f'__version__ = "{VERSION}"' + initial[version.end():]
    ).encode("utf-8")
    contents.update(_runtime_snapshot(home))
    contents["whisper.exe"] = _compile_launcher()
    contents["whisper-launcher.cs"] = _LAUNCHER.encode("utf-8")
    contents["whisper-launcher.py"] = (
        "import sys\nfrom pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
        "from whisper_lang.cli.main import main\nraise SystemExit(main())\n"
    ).encode("utf-8")
    contents["PACKAGING.txt"] = (
        "Windows x64 Whisper compiler + CLI + stdlib build bundle, label v1.0.0.\n"
        "Extract into a permanent directory. Run whisper.exe --version, or:\n"
        "  whisper.exe run app.wh\n"
        "  whisper.exe build app.wh --js -o app.js\n"
        "Python is bundled with its license. Its isolated _pth excludes host Python,\n"
        "PYTHONHOME/PYTHONPATH, registry paths and site-packages. No Whisper IDE is included.\n"
        "The console launcher requires the Windows .NET Framework.\n"
        "Rust/Node and optional third-party AI/Python dependencies remain external.\n"
        "CPython tests, idlelib, turtledemo and ensurepip are not shipped.\n"
        "The version is an assembly build label, not a full v1 release-gate sign-off.\n"
        "The manifest hashes every payload member. Native launcher compiler output\n"
        "can vary between builds; byte-for-byte reproducibility is not claimed.\n"
    ).encode("utf-8")
    manifest = {"format": 1, "distribution": "windows-bundled-python", "version": VERSION,
                "source_version": version.group(2), "release_qualified": False, "ide_included": False,
                "python_version": f"{sys.version_info.major}.{sys.version_info.minor}",
                "files": {name: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                          for name, data in sorted(contents.items())}}
    contents[MANIFEST] = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(prefix=output.name + ".", suffix=".part",
                                     dir=output.parent, delete=False) as temporary:
        staging = Path(temporary.name)
    try:
        with zipfile.ZipFile(staging, "w") as archive:
            for name, data in sorted(contents.items()):
                _zip_member(archive, name, data)
        verify_package(staging)
        smoke = _smoke_bundle(staging)
        os.replace(staging, output)
    finally:
        if staging.exists():
            staging.unlink()
    return {"output": str(output), "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "bytes": output.stat().st_size, "payload_files": len(manifest["files"]),
            "distribution": manifest["distribution"], "version": VERSION,
            "release_qualified": False, "core_smoke": smoke}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "whisper-compiler-v1.0.0-windows-x64.zip")
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--python-home", type=Path, default=Path(sys.base_prefix))
    options = parser.parse_args(argv)
    if not argv:
        import pytest

        result = pytest.main([str(ROOT / "tests" / "v10" / "test_whisp_710_compiler_package.py"), "-q", "-s"])
        if result:
            return result
    print(json.dumps(package_compiler(options.output, source_root=options.source_root,
                                     python_home=options.python_home), sort_keys=True))
    print("WHISP_710_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
