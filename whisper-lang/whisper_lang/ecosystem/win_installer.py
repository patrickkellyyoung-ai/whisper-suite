"""WHISP2-139-R2: render install_whisper.ps1 and plan a user PATH edit.

The script text is produced here. A dry run decides whether the bin
directory is already on PATH. This does not write the live user PATH.
"""
from __future__ import annotations

import unittest

TOKEN = "WHISP2-139-R2_OK"


class InstallError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def render_ps1(bin_dir: str) -> str:
    if not isinstance(bin_dir, str) or not bin_dir.strip():
        raise InstallError("empty")
    folder = bin_dir.strip()
    quoted = _ps_quote(folder)
    return (
        "# install_whisper.ps1 — prepend the Whisper bin directory to the user PATH\n"
        f"$Bin = {quoted}\n"
        "if (-not (Test-Path -LiteralPath $Bin)) { throw \"missing bin: $Bin\" }\n"
        "$UserPath = [Environment]::GetEnvironmentVariable('Path', 'User')\n"
        "if ($null -eq $UserPath) { $UserPath = '' }\n"
        "$Parts = @($UserPath -split ';' | Where-Object { $_ -ne '' })\n"
        "if ($Parts -notcontains $Bin) {\n"
        "    $Updated = (@($Bin) + $Parts) -join ';'\n"
        "    [Environment]::SetEnvironmentVariable('Path', $Updated, 'User')\n"
        "    Write-Output \"prepended $Bin\"\n"
        "} else {\n"
        "    Write-Output \"already present $Bin\"\n"
        "}\n"
    )


def plan_path(current: str, bin_dir: str) -> dict:
    if not isinstance(bin_dir, str) or not bin_dir.strip():
        raise InstallError("empty")
    folder = bin_dir.strip()
    parts = [part for part in (current or "").split(";") if part]
    folded = {part.lower() for part in parts}
    present = folder.lower() in folded
    updated = parts if present else [folder, *parts]
    return {
        "changed": not present,
        "path": ";".join(updated),
        "entries": len(updated),
    }


class InstallerTests(unittest.TestCase):
    def test_script_quotes_spaces_and_plan_prepends_once(self):
        folder = r"C:\Program Files\Whisper\bin"
        script = render_ps1(folder)
        self.assertIn("'C:\\Program Files\\Whisper\\bin'", script)
        self.assertIn("SetEnvironmentVariable", script)
        first = plan_path(r"C:\Windows", folder)
        self.assertTrue(first["changed"])
        self.assertTrue(first["path"].lower().startswith(folder.lower()))
        second = plan_path(first["path"], folder)
        self.assertFalse(second["changed"])
        self.assertEqual(second["entries"], first["entries"])

    def test_empty_dir(self):
        with self.assertRaises(InstallError) as empty:
            render_ps1("   ")
        self.assertEqual(empty.exception.code, "empty")


def main() -> None:
    result = unittest.TextTestRunner(verbosity=1).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(InstallerTests)
    )
    folder = r"C:\Program Files\Whisper\bin"
    script = render_ps1(folder)
    planned = plan_path(r"C:\Windows\system32;C:\Windows", folder)
    print(f"script_chars={len(script)} entries={planned['entries']} changed={planned['changed']}")
    if result.wasSuccessful() and planned["changed"]:
        print(TOKEN)
        print("PASS")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
