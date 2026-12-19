"""ATLAS3-189-R2: cross-OS Metal/Vulkan smoke gate.

Metal is eligible only on Darwin. Vulkan is present only when the
loader library actually loads. A Windows host cannot sign off Metal.
The CPU check is a real integer sum, not a placeholder.
"""
from __future__ import annotations

import ctypes
import sys
import unittest

TOKEN = "ATLAS3-189-R2_OK"


class OsError_(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def cpu_checksum(count: int) -> int:
    if isinstance(count, bool) or not isinstance(count, int) or count < 1 or count > 100_000:
        raise OsError_("malformed")
    return sum(i * i for i in range(count))


def vulkan_loader_present(platform: str) -> bool:
    if platform == "win32":
        name = "vulkan-1.dll"
        loader = getattr(ctypes, "WinDLL", None)
    elif platform == "linux":
        name = "libvulkan.so.1"
        loader = ctypes.CDLL
    elif platform == "darwin":
        name = "libvulkan.1.dylib"
        loader = ctypes.CDLL
    else:
        return False
    try:
        loader(name)
    except OSError:
        return False
    return True


def validate(platform: str | None = None, count: int = 137) -> dict:
    host = platform or sys.platform
    if host not in {"win32", "linux", "darwin"}:
        raise OsError_("missing")
    metal = host == "darwin"
    vulkan = vulkan_loader_present(host)
    checksum = cpu_checksum(count)
    return {
        "platform": host,
        "metal_eligible": metal,
        "vulkan_present": vulkan,
        "cpu_checksum": checksum,
        "metal_signed_off": metal and checksum > 0,
        "count": count,
    }


class CrossOsTests(unittest.TestCase):
    def test_this_host_does_not_sign_off_metal_unless_darwin(self):
        report = validate()
        self.assertEqual(report["platform"], sys.platform)
        self.assertEqual(report["metal_eligible"], sys.platform == "darwin")
        self.assertEqual(report["cpu_checksum"], sum(i * i for i in range(137)))
        if sys.platform != "darwin":
            self.assertFalse(report["metal_signed_off"])
        with self.assertRaises(OsError_) as bad:
            validate("haiku")
        self.assertEqual(bad.exception.code, "missing")
        with self.assertRaises(OsError_) as size:
            cpu_checksum(0)
        self.assertEqual(size.exception.code, "malformed")


def main() -> None:
    result = unittest.TextTestRunner(verbosity=1).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(CrossOsTests)
    )
    report = validate()
    print(
        f"platform={report['platform']} metal_eligible={report['metal_eligible']} "
        f"vulkan_present={report['vulkan_present']} cpu_checksum={report['cpu_checksum']} "
        f"metal_signed_off={report['metal_signed_off']}"
    )
    if result.wasSuccessful():
        print(TOKEN)
        print("PASS")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
