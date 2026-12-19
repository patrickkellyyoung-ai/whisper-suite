"""Native Unicode Windows .lnk creation with ShellLink COM and safe publication."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

__all__ = ["ShortcutInfo", "ShortcutError", "create_shortcut", "create_whisper_shortcut", "read_shortcut"]
_SHELL = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$config = [Console]::In.ReadToEnd() | ConvertFrom-Json
Add-Type -TypeDefinition @'
using System;
using System.Text;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;

[ComImport, Guid("000214F9-0000-0000-C000-000000000046"),
 InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IShellLinkW {
    void GetPath([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder path, int size, IntPtr data, uint flags);
    void GetIDList(out IntPtr list);
    void SetIDList(IntPtr list);
    void GetDescription([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder text, int size);
    void SetDescription([MarshalAs(UnmanagedType.LPWStr)] string text);
    void GetWorkingDirectory([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder path, int size);
    void SetWorkingDirectory([MarshalAs(UnmanagedType.LPWStr)] string path);
    void GetArguments([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder text, int size);
    void SetArguments([MarshalAs(UnmanagedType.LPWStr)] string text);
    void GetHotkey(out short key);
    void SetHotkey(short key);
    void GetShowCmd(out int command);
    void SetShowCmd(int command);
    void GetIconLocation([Out, MarshalAs(UnmanagedType.LPWStr)] StringBuilder path, int size, out int index);
    void SetIconLocation([MarshalAs(UnmanagedType.LPWStr)] string path, int index);
    void SetRelativePath([MarshalAs(UnmanagedType.LPWStr)] string path, uint reserved);
    void Resolve(IntPtr window, uint flags);
    void SetPath([MarshalAs(UnmanagedType.LPWStr)] string path);
}

public static class WhisperShortcutInterop {
    static object NewLink() {
        return Activator.CreateInstance(Type.GetTypeFromCLSID(
            new Guid("00021401-0000-0000-C000-000000000046")));
    }
    public static void Write(string path, string target, string arguments, string directory,
                             string description, string icon, int style) {
        object shell = NewLink();
        try {
            IShellLinkW link = (IShellLinkW)shell;
            link.SetPath(target);
            link.SetArguments(arguments);
            link.SetWorkingDirectory(directory);
            link.SetDescription(description);
            link.SetShowCmd(style);
            int index = 0;
            int separator = icon.LastIndexOf(',');
            if (separator >= 0 && Int32.TryParse(icon.Substring(separator + 1), out index))
                icon = icon.Substring(0, separator);
            link.SetIconLocation(icon, index);
            ((IPersistFile)shell).Save(path, true);
        } finally { Marshal.FinalReleaseComObject(shell); }
    }
    public static string[] Read(string path) {
        object shell = NewLink();
        try {
            ((IPersistFile)shell).Load(path, 0);
            IShellLinkW link = (IShellLinkW)shell;
            StringBuilder target = new StringBuilder(32768);
            StringBuilder arguments = new StringBuilder(32768);
            StringBuilder directory = new StringBuilder(32768);
            StringBuilder description = new StringBuilder(32768);
            StringBuilder icon = new StringBuilder(32768);
            int index, style;
            link.GetPath(target, target.Capacity, IntPtr.Zero, 4);
            link.GetArguments(arguments, arguments.Capacity);
            link.GetWorkingDirectory(directory, directory.Capacity);
            link.GetDescription(description, description.Capacity);
            link.GetIconLocation(icon, icon.Capacity, out index);
            link.GetShowCmd(out style);
            return new string[] { target.ToString(), arguments.ToString(), directory.ToString(),
                                  description.ToString(), icon.ToString() + "," + index, style.ToString() };
        } finally { Marshal.FinalReleaseComObject(shell); }
    }
}
'@
if ($config.action -eq 'create') {
    [WhisperShortcutInterop]::Write($config.path, $config.target, $config.arguments,
        $config.working_directory, $config.description, $config.icon_location, $config.window_style)
}
$values = [WhisperShortcutInterop]::Read($config.path)
$result = [ordered]@{
    path = $config.path
    target = $values[0]
    arguments = $values[1]
    working_directory = $values[2]
    description = $values[3]
    icon_location = $values[4]
    window_style = [int]$values[5]
}
[Console]::Out.Write(($result | ConvertTo-Json -Compress))
"""


class ShortcutError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class ShortcutInfo:
    path: str
    target: str
    arguments: str
    working_directory: str
    description: str
    icon_location: str
    window_style: int


def _shell(config: dict) -> ShortcutInfo:
    if os.name != "nt":
        raise ShortcutError("UNSUPPORTED_PLATFORM", "Windows Shell shortcuts require Windows")
    executable = shutil.which("powershell.exe")
    if executable is None:
        raise ShortcutError("POWERSHELL_NOT_FOUND", "Windows PowerShell is required for Unicode ShellLink interop")
    try:
        result = subprocess.run([executable, "-NoProfile", "-NonInteractive", "-Command", _SHELL],
                                input=json.dumps(config), capture_output=True,
                                text=True, encoding="utf-8", timeout=15)
    except subprocess.TimeoutExpired as error:
        raise ShortcutError("SHELL_TIMEOUT", "native shortcut operation timed out") from error
    if result.returncode:
        raise ShortcutError("SHELL_FAILED", result.stderr.strip() or result.stdout.strip())
    data = json.loads(result.stdout)
    return ShortcutInfo(**data)


def _link_path(path: Path | str) -> Path:
    target = Path(path).resolve()
    if target.suffix.lower() != ".lnk":
        raise ShortcutError("INVALID_INPUT", "shortcut path must end in .lnk")
    return target


def read_shortcut(path: Path | str) -> ShortcutInfo:
    link = _link_path(path)
    if not link.is_file():
        raise ShortcutError("NOT_FOUND", "shortcut does not exist")
    info = _shell({"action": "read", "path": str(link)})
    if not info.target:
        raise ShortcutError("INVALID_SHORTCUT", "shortcut has no target")
    return info


def create_shortcut(target: Path | str, path: Path | str, *, args: Iterable[str] = (),
                    working_directory: Path | str | None = None, description: str = "",
                    icon_location: str | None = None, window_style: int = 1,
                    overwrite: bool = False) -> ShortcutInfo:
    """Create a native shortcut at an explicit path, suitable for Desktop/Start Menu.

    Arguments use Windows command-line quoting. Configuration is JSON stdin,
    never interpolated into PowerShell. Save stages a real .lnk in the destination
    directory; Windows rename refuses an existing destination unless overwrite
    is explicitly requested. No Desktop/Start Menu is modified automatically.
    """
    if os.name != "nt":
        raise ShortcutError("UNSUPPORTED_PLATFORM", "Windows Shell shortcuts require Windows")
    link, executable = _link_path(path), Path(target).resolve()
    if not executable.is_file() or executable == link:
        raise ShortcutError("INVALID_INPUT", "target must be an existing, distinct file")
    directory = executable.parent if working_directory is None else Path(working_directory).resolve()
    if not directory.is_dir():
        raise ShortcutError("INVALID_INPUT", "working directory must exist")
    if isinstance(args, (str, bytes)):
        raise ShortcutError("INVALID_INPUT", "args must be an iterable of strings")
    arguments = tuple(args)
    if not all(isinstance(argument, str) and "\0" not in argument for argument in arguments):
        raise ShortcutError("INVALID_INPUT", "args must contain NUL-free strings")
    command_line = subprocess.list2cmdline(arguments)
    if len(command_line) > 8192:
        raise ShortcutError("INVALID_INPUT", "shortcut arguments exceed 8192 characters")
    if not isinstance(description, str) or "\0" in description or len(description) > 1024:
        raise ShortcutError("INVALID_INPUT", "description must be a NUL-free string of at most 1024 characters")
    if icon_location is not None and (not isinstance(icon_location, str) or "\0" in icon_location):
        raise ShortcutError("INVALID_INPUT", "icon_location must be a NUL-free string")
    try:
        for text in (*arguments, description, icon_location):
            if text is not None:
                text.encode("utf-8")
    except UnicodeEncodeError as error:
        raise ShortcutError("INVALID_INPUT", "shortcut text must contain valid Unicode") from error
    if type(window_style) is not int or window_style not in (1, 3, 7) or not isinstance(overwrite, bool):
        raise ShortcutError("INVALID_INPUT", "window_style must be 1/3/7 and overwrite must be bool")
    if link.exists() and not overwrite:
        raise ShortcutError("FILE_EXISTS", "shortcut exists; overwrite requires explicit opt-in")
    link.parent.mkdir(parents=True, exist_ok=True)
    staging = link.with_name(link.stem + "." + uuid.uuid4().hex + ".lnk")
    try:
        _shell({"action": "create", "path": str(staging), "target": str(executable),
                "arguments": command_line, "working_directory": str(directory),
                "description": description,
                "icon_location": str(executable) + ",0" if icon_location is None else icon_location,
                "window_style": window_style})
        try:
            if overwrite:
                os.replace(staging, link)
            else:
                os.rename(staging, link)
        except FileExistsError as error:
            raise ShortcutError("FILE_EXISTS", "shortcut was created concurrently") from error
    finally:
        if staging.exists():
            staging.unlink()
    return read_shortcut(link)


def create_whisper_shortcut(source: Path | str, path: Path | str, *, args: Iterable[str] = (),
                            python: Path | str = sys.executable, description: str = "",
                            overwrite: bool = False) -> ShortcutInfo:
    """Point at the real Whisper CLI using this package, while preserving app cwd.

    Mirrors the installed CLI's source bootstrap without installing extra files.
    A source checkout remains required when the package is not installed.
    """
    script = Path(source).resolve()
    if not script.is_file() or script.suffix.lower() != ".wh":
        raise ShortcutError("INVALID_INPUT", "source must be an existing .wh application")
    if isinstance(args, (str, bytes)):
        raise ShortcutError("INVALID_INPUT", "args must be an iterable of strings")
    bootstrap = (f"import sys;sys.path.insert(0,{str(ROOT)!r});"
                 "from whisper_lang.cli.main import main;raise SystemExit(main(sys.argv[1:]))")
    return create_shortcut(python, path, args=("-c", bootstrap, "run", str(script), *tuple(args)),
                           working_directory=script.parent, description=description, overwrite=overwrite)


def main() -> int:
    import pytest

    result = pytest.main([str(ROOT / "tests" / "v04" / "test_whisp_585_shortcut.py"), "-q"])
    if result == 0:
        print("WHISP_585_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
