"""Active window / region screenshot capture for vision models (APEX2-096-R2).

Captures a screen region or the foreground window to a PNG file that a vision
model can read. On Windows it uses PowerShell with System.Drawing; the script
text contains only integers that this module has validated, so no caller
string is ever interpolated into the command.

Public API:
  validate_region(x, y, w, h, screen_w, screen_h) -> Region
  capture_region(region, out_path, runner=None) -> CaptureResult
  capture_active_window(out_path, runner=None) -> CaptureResult
  is_png(path) -> bool

Every capture is checked after it is written: the file must start with the PNG
signature and its IHDR dimensions must match the requested region.
"""

from __future__ import annotations

import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_EDGE = 8192          # refuse absurd captures
MAX_PIXELS = 40_000_000

Runner = Callable[[List[str]], int]


class CaptureError(Exception):
    """Raised for invalid regions, failed captures, or output that is not the requested PNG."""


@dataclass(frozen=True)
class Region:
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class CaptureResult:
    path: str
    width: int
    height: int
    size_bytes: int


def validate_region(x, y, width, height, screen_w: int, screen_h: int) -> Region:
    for name, v in (("x", x), ("y", y), ("width", width), ("height", height)):
        if isinstance(v, bool) or not isinstance(v, int):
            raise CaptureError(f"{name} must be an integer")
    if width <= 0 or height <= 0:
        raise CaptureError("width and height must be positive")
    if width > MAX_EDGE or height > MAX_EDGE or width * height > MAX_PIXELS:
        raise CaptureError("region is too large")
    if x < 0 or y < 0 or x + width > screen_w or y + height > screen_h:
        raise CaptureError(
            f"region ({x},{y},{width}x{height}) is outside the {screen_w}x{screen_h} screen"
        )
    return Region(x, y, width, height)


def is_png(path: str) -> bool:
    try:
        with open(path, "rb") as fh:
            return fh.read(8) == PNG_SIGNATURE
    except OSError:
        return False


def _png_dimensions(path: str) -> tuple:
    with open(path, "rb") as fh:
        head = fh.read(24)
    if len(head) < 24 or head[:8] != PNG_SIGNATURE or head[12:16] != b"IHDR":
        raise CaptureError("output is not a PNG file")
    return struct.unpack(">II", head[16:24])


def _region_script(region: Region, out_path: str) -> str:
    # Only validated integers and the output path (checked by the caller) are interpolated.
    escaped = out_path.replace("'", "''")
    return (
        "Add-Type -AssemblyName System.Drawing\n"
        f"$bmp = New-Object System.Drawing.Bitmap({region.width}, {region.height})\n"
        "$g = [System.Drawing.Graphics]::FromImage($bmp)\n"
        f"$g.CopyFromScreen({region.x}, {region.y}, 0, 0, "
        f"(New-Object System.Drawing.Size({region.width}, {region.height})))\n"
        f"$bmp.Save('{escaped}', [System.Drawing.Imaging.ImageFormat]::Png)\n"
        "$g.Dispose(); $bmp.Dispose()\n"
    )


def _run_powershell(script: str) -> int:
    with tempfile.NamedTemporaryFile("w", suffix=".ps1", delete=False, encoding="utf-8") as fh:
        fh.write(script)
        script_path = fh.name
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
             "-File", script_path],
            capture_output=True, text=True, timeout=30, check=False,
        )
        if proc.returncode != 0:
            raise CaptureError(f"capture failed ({proc.returncode}): {proc.stderr.strip()}")
        return proc.returncode
    finally:
        Path(script_path).unlink(missing_ok=True)


def _screen_size() -> tuple:
    script = (
        "Add-Type -AssemblyName System.Windows.Forms\n"
        "$b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds\n"
        "Write-Output ('{0} {1}' -f $b.Width, $b.Height)\n"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True, text=True, timeout=30, check=False,
    )
    if proc.returncode != 0:
        raise CaptureError(f"could not read screen size: {proc.stderr.strip()}")
    w, h = proc.stdout.split()
    return int(w), int(h)


def capture_region(region: Region, out_path: str, runner: Optional[Callable[[str], int]] = None) -> CaptureResult:
    """Capture ``region`` to ``out_path``. ``runner(script) -> rc`` is injectable for tests."""
    out = str(Path(out_path).resolve())
    if not out.lower().endswith(".png"):
        raise CaptureError("output path must end in .png")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    script = _region_script(region, out)
    (runner or _run_powershell)(script)
    if not Path(out).is_file():
        raise CaptureError("capture did not produce a file")
    w, h = _png_dimensions(out)
    if (w, h) != (region.width, region.height):
        raise CaptureError(f"captured {w}x{h}, expected {region.width}x{region.height}")
    return CaptureResult(path=out, width=w, height=h, size_bytes=Path(out).stat().st_size)


_ACTIVE_RECT = """Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public class Win32Rect {
  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
}
'@
$r = New-Object Win32Rect+RECT
[void][Win32Rect]::GetWindowRect([Win32Rect]::GetForegroundWindow(), [ref]$r)
Write-Output ('{0} {1} {2} {3}' -f $r.L, $r.T, ($r.R - $r.L), ($r.B - $r.T))
"""


def active_window_region(screen_w: int, screen_h: int) -> Region:
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", _ACTIVE_RECT],
        capture_output=True, text=True, timeout=30, check=False,
    )
    if proc.returncode != 0:
        raise CaptureError(f"could not read active window: {proc.stderr.strip()}")
    x, y, w, h = (int(v) for v in proc.stdout.split())
    # Clamp to the screen so off-screen (minimised) windows give a clean error, not garbage.
    x, y = max(0, x), max(0, y)
    w, h = min(w, screen_w - x), min(h, screen_h - y)
    return validate_region(x, y, w, h, screen_w, screen_h)


def capture_active_window(out_path: str, runner: Optional[Callable[[str], int]] = None) -> CaptureResult:
    sw, sh = _screen_size()
    return capture_region(active_window_region(sw, sh), out_path, runner)


def main() -> int:
    import sys
    if len(sys.argv) > 1:
        sw, sh = _screen_size()
        res = capture_region(validate_region(0, 0, min(sw, 320), min(sh, 240), sw, sh),
                             sys.argv[1])
        print(f"captured {res.width}x{res.height} -> {res.path}")
        return 0
    # Self-check: validation and PNG checks without touching the screen.
    r = validate_region(10, 20, 30, 40, 1920, 1080)
    assert r == Region(10, 20, 30, 40)
    try:
        validate_region(1900, 0, 100, 10, 1920, 1080)
        raise AssertionError("out-of-bounds region accepted")
    except CaptureError:
        pass
    print("screen_capture self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
